"""Build data/care.db from the clean files, prove the constraints work, write counts and test results."""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")          # off by default in SQLite, so every connection sets it
    return con


def py(v):
    """NaN -> None and numpy scalars -> plain Python, which sqlite3 can bind."""
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v


def rows(df):
    return [tuple(py(v) for v in r) for r in df.itertuples(index=False)]


def load(con):
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    sub_cols = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                "retention_offer_declined", "churned"]            # *_imputed / flag columns stay out
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    spec = [("plans", plans, list(plans.columns)), ("agents", agents, list(agents.columns)),
            ("subscribers", subs, sub_cols), ("tickets", tickets, list(tickets.columns)),
            ("monthly_usage", usage, list(usage.columns))]      # parents before children
    for table, df, cols in spec:
        marks = ",".join("?" * len(cols))
        con.executemany("INSERT INTO %s (%s) VALUES (%s)" % (table, ",".join(cols), marks), rows(df[cols]))
    con.commit()


def constraint_tests(con):
    base = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
            "monthly_charges_inr, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?)")
    good = ("Test User", "Delhi", "P01", "month-to-month", 12, 299, 0, 0, 0)
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        ("fk_unknown_plan", base, ("S9001", good[0], "9000000001", good[1], "P99") + good[3:]),
        ("pk_duplicate", base, ("S0001", good[0], "9000000002") + good[1:]),
        ("unique_phone", base, ("S9003", good[0], existing_phone) + good[1:]),
        ("not_null_name", base, ("S9004", None, "9000000004") + good[1:]),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, "
         "resolution_hours, text) VALUES (?,?,?,?,?,?,?,?,?,?)",
         ("T9999", "S9999", "2026-10-01 10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "test")),
    ]
    out = []
    for name, sql, params in tests:
        try:
            con.execute(sql, params)
            out.append((name, "false", ""))
        except sqlite3.IntegrityError as e:
            out.append((name, "true", str(e)))
        finally:
            con.rollback()
    # defaults: leave country and support_calls_30d out of the insert and read them back
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9005','Test User','9000000005','Delhi','P01','month-to-month',12,299,0,0,0)")
    c, n = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9005'").fetchone()
    out.append(("defaults", "false", "country=%s;support_calls_30d=%s" % (c, n)))
    con.rollback()
    pd.DataFrame(out, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    load(con)
    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
              for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    constraint_tests(con)
    after = [con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0] for t, _ in counts]
    assert after == [n for _, n in counts], "a test insert was not rolled back"
    con.close()
    print(counts)


if __name__ == "__main__":
    main()
