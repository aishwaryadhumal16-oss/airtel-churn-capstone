# Airtel Care and Retention Desk: churn model and grounded care assistant

All data is synthetic (see `generate_data.py`). Money is in INR. Status: **Part A complete**; Parts B to E to follow.

## How to run

Python 3.12 or newer, from the repository root, in this order:

```
pip install -r requirements.txt
python generate_data.py          # prints 2450 3582 8 30 16 40 14 and writes eight files into data/
python part_a_ingest.py          # fetches tickets through mock_api.py, writes outputs/ingest_report.json
python part_a_clean.py           # audit, validation, cleaning, imputation experiment (also re-runs the ingest)
```

Commands for Parts B to E will be appended here as each Part is finished. No key is needed: the ticket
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
