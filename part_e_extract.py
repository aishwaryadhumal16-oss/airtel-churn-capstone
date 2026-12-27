"""E1: validated ticket extraction with retry and feedback, measured at max_attempts 1, 2 and 3."""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

OUT = "outputs/"
ISSUE_OF_CATEGORY = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Return a dict with status, attempts, failure_reason, result, calls and prompt_chars."""
    feedback, chars, reason, result = "", 0, None, None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason = "parse"
            feedback = "Your previous response was invalid: it could not be read as a single JSON object (%s)." % e.__class__.__name__
            continue
        problems = check(result)
        if not problems:
            return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                    "prompt_chars": chars}
        reason = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": chars}


def main():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    cleaned = [clean_for_prompt(t) for t in tickets["text"]]
    before, after = int(tickets["text"].str.len().sum()), sum(len(c) for c in cleaned)
    with open(OUT + "prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after, "reduction_pct": round(100 * (1 - after / before), 2)}, f, indent=2)

    trade, results = [], {}
    for m in (1, 2, 3):
        runs = [extract(t, c, m) for t, c in zip(tickets["ticket_id"], cleaned)]
        results[m] = runs
        acc = sum(r["status"] == "accepted" for r in runs)
        calls = sum(r["attempts"] for r in runs)
        trade.append((m, acc, len(runs) - acc, round(calls / len(runs), 4), sum(r["prompt_chars"] for r in runs)))
    pd.DataFrame(trade, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        OUT + "extraction_tradeoff.csv", index=False)

    rows = []
    for tid, r in zip(tickets["ticket_id"], results[2]):
        ok = r["status"] == "accepted"
        rows.append((tid, r["status"], r["attempts"], r["failure_reason"],
                     r["result"]["issue_type"] if ok else "", r["result"]["urgency"] if ok else ""))
    pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]).to_csv(
        OUT + "extraction_results.csv", index=False)

    gold = dict(zip(tickets["ticket_id"], tickets["category"].map(ISSUE_OF_CATEGORY)))
    accepted = [(tid, r["result"]["issue_type"]) for tid, r in zip(tickets["ticket_id"], results[2]) if r["status"] == "accepted"]
    agree = sum(issue == gold[tid] for tid, issue in accepted) / len(accepted)
    with open(OUT + "extraction_quality.json", "w") as f:
        json.dump({"accepted": len(accepted), "issue_type_agreement": round(agree, 4)}, f, indent=2)


if __name__ == "__main__":
    main()
