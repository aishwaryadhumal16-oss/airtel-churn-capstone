# Airtel Care and Retention Desk: churn model and grounded care assistant

All data is synthetic (see `generate_data.py`). Money is in INR. Status: **Parts A and B complete**; Parts C to E to follow.

## How to run

Python 3.12 or newer, from the repository root, in this order:

```
pip install -r requirements.txt
python generate_data.py          # prints 2450 3582 8 30 16 40 14 and writes eight files into data/
python part_a_ingest.py          # fetches tickets through mock_api.py, writes outputs/ingest_report.json
python part_a_clean.py           # audit, validation, cleaning, imputation experiment (also re-runs the ingest)
python build_db.py               # builds data/care.db (git-ignored), db_counts.csv, constraint_tests.csv
python run_queries.py            # runs the nine queries in queries.sql into outputs/sql_<name>.csv
python part_b_reconcile.py       # pandas and DuckDB checks, engine timings, copies q09 to outputs/subscriber_features.csv
```

Commands for Parts C to E will be appended here as each Part is finished. No key is needed: the ticket
service and the language/embedding models are the provided offline stand-ins. `CARE_API_TOKEN` is optional and
defaults to the public `demo-key`.

## Part A answers

**A-1.** Three findings would distort a churn model most. (1) The 50 duplicate rows (30 exact, 20 stale; `exact_duplicate_rows` 30,
`key_duplicate_rows_after_exact` 20) count some subscribers twice, can put the same person in both the training and the test split,
and the stale copies carry old charges. (2) Tenure is unusable on 96 rows (`missing_tenure_months` 90 plus `tenure_out_of_range` 6, such as 999 or 480 months);
tenure is a strong churn driver, and a value like 999 would also stretch any scaling. (3) Monthly charges are unusable on 68 rows (`missing_monthly_charges_inr` 60 plus
`monthly_charges_not_positive` 8); charges are another main driver, and negative prices would bend the fitted relationship. The other findings (13 spellings of contract,
32 spellings of city, unparseable dates) are cosmetic or affect columns the model does not use.

**A-2. Trade-off.** I imputed `monthly_charges_inr` with the median within `plan_id`: its error is INR 50.25 per subscriber
against INR 194.38 for the global mean and INR 187.15 for the global median (`outputs/imputation_experiment.csv`).
A wrong choice would have mis-stated a hidden charge by about INR 137 to 144 more per subscriber (136.90 to 144.13), because a price is mostly fixed by the plan.
The global median would be better when `plan_id` is itself missing or unreliable, or when a plan has too few rows for its own median to be stable.

## Part B answers

**B-1. Trade-off.** For a nightly job on 100 million rows I would use DuckDB: it is columnar, runs window functions in parallel and can spill to disk,
whereas pandas must hold every column in memory and SQLite is a single-threaded row store. My measured seconds do not prove this, and I say so plainly
(`outputs/engine_comparison.csv`, measured on tables of a few thousand rows, not 100 million): q07 took 0.0051 s in SQLite, 0.0054 s in pandas and 0.0197 s in DuckDB,
and q08 took 0.0189 s, 0.0347 s and 0.0252 s. On this small table the differences are milliseconds, and DuckDB's q07 time includes starting an engine and copying a DataFrame into it.
The choice rests on how each engine scales, not on these numbers. From q05, UNION ALL gives 1,501 and UNION gives 1,261; the 240 difference is exactly `n_intersect`:
the subscribers who raised both a billing and a router ticket, who UNION ALL counts twice. UNION ALL is right when counting rows or events, or when the sides cannot overlap
(and it is cheaper, with no de-duplication); UNION is right when the question is about distinct subscribers reached by either category.

**B-2.**
- `fk_unknown_plan` (plan P99): stops a subscriber whose plan was mistyped or never set up; without it, plan-based joins and the INNER JOIN in q02 would silently drop that subscriber from the revenue and churn-by-plan figures.
- `pk_duplicate` (a second S0001): stops one subscriber ID being reused; without it, joins to tickets and usage would double-count and the model would train on the same person twice.
- `unique_phone` (a reused phone number): stops the same line being attached to two accounts; without it, the team could call the wrong person or the same person twice, and port-out or SIM checks would hit the wrong record.
- `not_null_name` (a NULL name): stops a call-list row with nobody to ask for; without it, filters such as `LIKE 'A%'` in q01 would silently skip the row.
- `fk_unknown_subscriber` (a ticket for S9999): stops an orphan ticket that belongs to nobody; without it, ticket counts and resolution times would include tickets no feature row could ever join to, so `tickets_90d` would stop adding up to 3,568.
