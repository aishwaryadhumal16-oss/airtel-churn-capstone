"""Recompute q02, q03, q05, q07 and q08 in pandas (and q07 in DuckDB) and compare them with the SQLite results.

Why the comparison tolerance is 0.01 + 1e-9: SQLite's ROUND rounds a half away from zero, while pandas (NumPy)
rounds a half to the even digit, so the two engines can differ by exactly 0.01 on an exact half (the q08 row of
S1861 is -15.63 in SQLite and -15.62 in pandas). abs(-15.63 - -15.62) is 0.010000000000001563 in floating point,
so a literal <= 0.01 would fail; the 1e-9 absorbs that floating-point error.
"""
import re
import shutil
import sqlite3
import statistics
import time

import duckdb
import numpy as np
import pandas as pd

ATOL = 0.01 + 1e-9
Q07_COLS = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
Q08_COLS = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]

subs = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/plans.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")


def queries():
    parts = re.split(r"^-- name: (\w+)\s*$", open("queries.sql", encoding="utf-8").read(), flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


# ------------------------------------------------------------------ pandas versions
def pandas_q02():
    g = subs.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                    avg_charges_inr=("monthly_charges_inr", "mean"),
                                    churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03():
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"], as_index=False)["subscriber_id"].count()
    return g.rename(columns={"subscriber_id": "subscribers"})


def pandas_q05():
    b = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    r = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r),
                          "n_intersect": len(b & r), "n_billing_only": len(b - r)}])


def pandas_q07():
    d = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    return d.loc[d["row_num"] <= 3, Q07_COLS].reset_index(drop=True)


def pandas_q08():
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["avg3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u["month"] == "2026-10"]
    return pd.DataFrame({"subscriber_id": o["subscriber_id"], "usage_oct_gb": o["data_gb"],
                         "usage_sep_gb": o["prev"],
                         "usage_change_pct": (100.0 * (o["data_gb"] - o["prev"]) / o["prev"]).round(2),
                         "usage_3m_avg_gb": o["avg3"].round(2)}).reset_index(drop=True)


# ------------------------------------------------------------------ DuckDB versions (same SQL idea, on DataFrames)
def duck(sql):
    con = duckdb.connect()
    con.register("subscribers", subs)
    con.register("monthly_usage", usage)
    return con.execute(sql).df()


DUCK_Q07 = """
WITH ranked AS (
  SELECT city, subscriber_id, monthly_charges_inr,
         ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
         RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
         DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
         ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
  FROM subscribers)
SELECT * FROM ranked WHERE row_num <= 3 ORDER BY city, row_num"""

DUCK_Q08 = """
WITH u AS (
  SELECT subscriber_id, month, data_gb,
         LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
         AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
  FROM monthly_usage)
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct, ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM u WHERE month = '2026-10' ORDER BY subscriber_id"""


# ------------------------------------------------------------------ comparison and timing
def same(a, b):
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return False
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.isclose(a[c].astype(float), b[c].astype(float), atol=ATOL, rtol=0, equal_nan=True).all():
                return False
        elif list(a[c]) != list(b[c]):
            return False
    return True


def seconds(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return round(statistics.median(times), 4)


def main():
    q = queries()
    sql = {n: pd.read_csv("outputs/sql_%s.csv" % n) for n in
           ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations", "q07_top_per_city", "q08_usage_trend"]}
    checks = [("q02_plan_summary", "pandas", pandas_q02()), ("q03_plan_leftjoin", "pandas", pandas_q03()),
              ("q05_set_operations", "pandas", pandas_q05()), ("q07_top_per_city", "pandas", pandas_q07()),
              ("q08_usage_trend", "pandas", pandas_q08()), ("q07_top_per_city", "duckdb", duck(DUCK_Q07)[Q07_COLS])]
    rows = []
    for name, engine, other in checks:
        s = sql[name]
        rows.append((name.split("_")[0], engine, len(s), len(other), str(same(s, other)).lower()))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", q["q01_filter"])
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % len(con.execute(unpaged).fetchall()))

    timing = [("sqlite", "q07", seconds(lambda: con.execute(q["q07_top_per_city"]).fetchall())),
              ("sqlite", "q08", seconds(lambda: con.execute(q["q08_usage_trend"]).fetchall())),
              ("pandas", "q07", seconds(pandas_q07)), ("pandas", "q08", seconds(pandas_q08)),
              ("duckdb", "q07", seconds(lambda: duck(DUCK_Q07))), ("duckdb", "q08", seconds(lambda: duck(DUCK_Q08)))]
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    con.close()


if __name__ == "__main__":
    main()
