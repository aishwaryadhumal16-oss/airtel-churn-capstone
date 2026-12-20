"""Audit, validate and clean the subscribers, tickets and usage; write data/clean/* and outputs/*."""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from part_a_ingest import ingest
from schema_check import MISSING, SCHEMA, validate_record

RAW_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "total_billed_inr", "support_calls_30d", "autopay", "signup_date", "last_updated", "cancellation_reason",
            "retention_offer_declined", "churned"]
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
               "resolution_hours", "text"]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def read_plans():
    return pd.read_csv("data/plans.csv")


# ---------------------------------------------------------------- audit
def is_missing_series(s):
    return s.str.strip().isin(MISSING)


def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    tenure, charges = num("tenure_months"), num("monthly_charges_inr")
    total = num("total_billed_inr")
    ok = tenure.between(1, 72) & (charges > 0)
    plan_ids = raw["plan_id"].str.strip()
    nodup = raw.drop_duplicates()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(nodup.duplicated(subset="subscriber_id").sum())),
        ("missing_tenure_months", int(is_missing_series(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_series(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_series(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_series(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int((ok & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~is_missing_series(raw["plan_id"]) & ~plan_ids.isin(plans["plan_id"])).sum())),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


# ---------------------------------------------------------------- validation
def validate_frame(df, stage):
    counts, bad_rows = {}, 0
    for rec in df.to_dict("records"):
        problems = validate_record(rec, SCHEMA)
        bad_rows += bool(problems)
        for p in problems:
            counts[p] = counts.get(p, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ---------------------------------------------------------------- cleaning steps (each works on a copy)
def trim_all(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.split().str.join(" ")
    return df


def mark_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def normalise_text(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .str.replace("mnth-to-month", "month-to-month", regex=False))
    df["city"] = df["city"].str.title()
    return df


def dedupe_rows(df):
    df = df.copy().drop_duplicates()
    n_exact = len(df)
    df["_order"] = range(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_order"]).drop_duplicates("subscriber_id", keep="last")
    return df.drop(columns="_order"), n_exact


def reject_plans(df, plans):
    df = df.copy()
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans["plan_id"])
    rej = [("subscriber", r, "missing_plan_id") for r in df.loc[missing, "subscriber_id"]]
    rej += [("subscriber", r, "unknown_plan_id") for r in df.loc[unknown, "subscriber_id"]]
    return df[~missing & ~unknown].copy(), rej


def to_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def fix_dates(df):
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing(df):
    df = df.copy()
    ok = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = ok & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def clean_subscribers(raw, plans):
    """Full cleaning run on a copy of the raw frame. Returns (clean frame, info dict, rejection list)."""
    df = mark_missing(trim_all(raw))
    df = normalise_text(df)
    df, n_after_exact = dedupe_rows(df)
    n_exact = len(raw) - n_after_exact
    n_stale = n_after_exact - len(df)
    df, rej = reject_plans(df, plans)
    df = to_numeric(df)
    df = impute(df)
    df = fix_dates(df)
    df = flag_billing(df)
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(float).astype(int)
    df = df[OUT_COLS]
    info = {"exact_duplicates_dropped": n_exact, "stale_key_duplicates_dropped": n_stale,
            "rejected_subscribers": len(rej),
            "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
            "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
            "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
            "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
            "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum())}
    return df, info, rej


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- imputation experiment
def imputation_experiment(clean):
    pool = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hidden = rng.sample(range(len(pool)), 200)
    mask = pool.index.isin(hidden)
    known, test = pool[~mask], pool[mask]
    pred = {"global_mean": pd.Series(known["monthly_charges_inr"].mean(), index=test.index),
            "global_median": pd.Series(known["monthly_charges_inr"].median(), index=test.index),
            "plan_median": test["plan_id"].map(known.groupby("plan_id")["monthly_charges_inr"].median())}
    rows = [(k, float((test["monthly_charges_inr"] - v).abs().mean())) for k, v in pred.items()]
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).round(2).to_csv("outputs/imputation_experiment.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    plans = read_plans()
    raw = read_raw()
    audit(raw, plans)

    # clean subscribers twice; the two files must be byte-identical
    hashes = []
    for _ in range(2):
        clean, info, rejected = clean_subscribers(raw, plans)
        clean.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256_of("data/clean/subscribers.csv"))
    assert hashes[0] == hashes[1], "cleaning is not repeatable"

    # validation report: raw records, then cleaned records as strings
    clean_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    rows = validate_frame(raw, "raw") + validate_frame(clean_str, "clean")
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv("outputs/validation_report.csv", index=False)

    # tickets
    ids = set(clean["subscriber_id"])
    tickets = pd.DataFrame(ingest(), columns=TICKET_COLS)
    orphan_t = ~tickets["subscriber_id"].isin(ids)
    rejected += [("ticket", t, "orphan_subscriber") for t in tickets.loc[orphan_t, "ticket_id"]]
    tickets = tickets[~orphan_t].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"])
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    tickets.to_csv("data/clean/tickets.csv", index=False)

    # usage
    usage = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~usage["subscriber_id"].isin(ids)
    rejected += [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber")
                 for s, m in zip(usage.loc[orphan_u, "subscriber_id"], usage.loc[orphan_u, "month"])]
    usage = usage[~orphan_u]
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)
    log = dict(info)
    log.update({"subscribers_out": len(clean), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": int(orphan_t.sum()), "rejected_usage_rows": int(orphan_u.sum()),
                "sha256_run1": hashes[0], "sha256_run2": hashes[1]})
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(clean)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
