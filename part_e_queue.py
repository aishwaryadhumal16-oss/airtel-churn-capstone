"""E5: two queues of 25 tickets, urgency only and risk aware, evaluated by the churn rate of their subscribers."""
import json

import pandas as pd

OUT = "outputs/"
URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}


def churn_rate(queue, churned):
    subs = queue["subscriber_id"].unique()
    return float(churned.loc[subs].mean()), len(subs)


def main():
    ext = pd.read_csv(OUT + "extraction_results.csv", keep_default_na=False)
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv(OUT + "churn_scores.csv")
    feats = pd.read_csv(OUT + "subscriber_features.csv").set_index("subscriber_id")
    df = ext.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["u"] = df["urgency"].map(URGENCY)
    df["b"] = df["risk_band"].map(BAND)

    urg = df.sort_values(["u", "created_at", "ticket_id"]).head(25)
    risk = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(25)
    risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        OUT + "priority_queue.csv", index=False)

    base = float(feats["churned"].mean())
    u_rate, u_n = churn_rate(urg, feats["churned"])
    r_rate, r_n = churn_rate(risk, feats["churned"])
    ev = {"base_churn_rate": round(base, 4), "urgency_only_distinct_subscribers": u_n,
          "urgency_only_churn_rate": round(u_rate, 4), "risk_aware_distinct_subscribers": r_n,
          "risk_aware_churn_rate": round(r_rate, 4), "risk_aware_lift": round(r_rate / base, 2),
          "urgency_only_low_band_tickets": int((urg["risk_band"] == "Low").sum())}
    with open(OUT + "queue_evaluation.json", "w") as f:
        json.dump(ev, f, indent=2)


if __name__ == "__main__":
    main()
