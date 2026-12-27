# Airtel Care and Retention Desk: churn model and grounded care assistant

All data is synthetic (see `generate_data.py`). Money is in INR. Status: **Parts A to D complete**; Part E to follow.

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
python part_c_stats.py           # descriptives, outliers, sampling, CLT, five tests, intervals, error rates
pytest -q tests/test_charts.py > outputs/pytest_charts.txt    # chart contract tests (pytest.ini sets pythonpath = .)
python part_d_model.py           # leakage scan, 16-model comparison, imbalance, threshold by rupees, churn scores
```

Commands for Part E will be appended here as each Part is finished. No key is needed: the ticket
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

## Part C answers

**C-1.** (Closed tickets, alpha 0.05, `outputs/hypothesis_tests.csv`.)
- **T1.** H0: mean resolution time is 24 hours; H1: it is not 24. A one-sample t test, because one group is compared with a fixed target (the promise). t = 7.30, df 3,491, p below 0.001, reject H0. Care takes longer than 24 hours on average (26.07 hours), so the promise is not kept on average.
- **T2.** H0: weekday and weekend tickets have the same mean time; H1: they differ. A two-sample test, because these are different tickets, not matched pairs. t = -1.34, df 3,490, p = 0.18, fail to reject. There is no evidence that weekend tickets are handled differently; that is not proof they are the same.
- **T3.** H0: the mean change (before minus after) is 0; H1: it is not 0. A paired t test, because the same 30 agents are measured twice and pairing removes differences between agents. t = 4.82, df 29, p below 0.001, reject. Agents are faster after the training, by 2.47 hours on average.
- **T4.** H0: the four metro cities have equal mean resolution time; H1: at least one differs. One-way ANOVA, because there are more than two groups and many pairwise t tests would inflate false alarms. F = 12.38, df 3, p = 5.0e-08, reject. At least one city is slower or faster; ANOVA does not say which (the intervals in `confidence_intervals.csv` point to Hyderabad, 30.12 hours, against Bengaluru, 23.55).
- **T5.** H0: the channel mix does not depend on city; H1: it does. A chi-square test of independence, because both variables are categories and the data are counts, not means. chi-square = 42.39, df 6, p = 1.5e-07, reject. The way customers reach care differs from city to city.

**C-2. Trade-off.** The measured Type I error rate (true mean 24, `error_rates.csv`) is 0.0685 at 40 tickets per study and 0.0555 at 160, both near the nominal 0.05; the small-sample excess is plausible because the data are strongly right-skewed (skew 2.06), though I did not test that explanation. At a true mean of 28 hours the power is 0.26 at 40 tickets (Type II error 0.74) and 0.8915 at 160 (Type II error 0.1085). Moving from 40 to 160 costs 120 extra tickets to review per study (four times the effort) and raises the chance of catching a 4-hour slip from about one in four to nearly nine in ten.

**C-3.**
- **City bar chart.** Audience: regional care managers. Message: "Hyderabad tickets take 30.1 hours on average, 6.6 more than Bengaluru." A bar chart fits because it compares one number across four categories, and the y-axis starts at 0 so the bar lengths are honest.
- **Resolution histogram.** Audience: the care team lead who sets the service promise. Message: "Half of 3,492 closed tickets finish within 21.9 hours, but a long tail runs to 194." A histogram fits because the question is the shape of one continuous variable; the tail is why the mean (26.07) sits above the median and why a single average misleads.
- **Correlation heatmap.** Audience: the analysts choosing churn features. Message: "usage_change_pct has the strongest pre-cancellation link to churn (r = -0.30)." A heatmap fits because it shows every pairwise correlation at once, including features that overlap. `retention_offer_declined` is left out of the title because it is recorded at cancellation (see Part D).

**C-4. Trade-off.** For manual review of slow tickets I would use the IQR rule at 1.5 (`outliers.csv`): the fence is 59.9 hours (Q3 32.9 plus 1.5 times the IQR of 18.0) and it sends 160 tickets, about 1.8 a day over the 90 days. The stricter IQR rule at 3.0 sends only 34 (fence 86.9 hours) but misses 126 tickets between 59.9 and 86.9 hours. The looser IQR rule at 1.0 sends 254 (fence 50.9 hours), adding 94 tickets of review work for tickets only slightly past the 50.9-hour fence. The z-score rule at 3 sends 64 and is distorted by the skewed tail, which inflates the mean and standard deviation it relies on.

## Part D answers

**D-1.** The two leaks are `retention_offer_declined` and `cancellation_reason`. Both are recorded as part of the cancellation process, so they are filled in when
or after a subscriber leaves, not before; at the moment we want to predict churn they do not exist yet. `leakage_scan.csv` shows single-feature AUCs of 0.923 and 1.000
(every honest feature is 0.72 or lower), and `leakage_model_comparison.csv` shows the effect: test AUC 0.860 on the clean features against 1.000 with the leaks, and the largest
coefficient is 3.64 against a median of 0.17 for the others (about 21 times). One production check that would catch a similar column early is the same automated single-feature
AUC scan on every retraining run, failing the run if any one column reaches 0.90 alone; a column that nearly predicts the target by itself is almost always recorded after it.

**D-2. Trade-off.** I would ship the logistic regression (`model_comparison.csv`, 5-fold cross-validation on the training rows): CV AUC 0.878 (two-standard-deviation range 0.823 to 0.934),
CV F1 0.545, CV accuracy 0.898 against train accuracy 0.902, so it is not overfitting. I rejected `dt_entropy` (unlimited depth): train accuracy 1.000 against CV accuracy 0.842 and CV AUC only 0.671,
so it memorises the training rows. I rejected `rf_100`: train accuracy 0.9999 against CV accuracy 0.891, and its CV AUC of 0.851 (range 0.775 to 0.927) is below the logistic regression's
while it fits about 26 times slower (0.158 s against 0.006 s). The cost of my pick: a linear model cannot capture interactions, and the closest rival, `gb_lr0.1` (CV AUC 0.870), is within one
standard deviation of it, so I cannot claim the logistic regression is truly better, only that it is not worse, is far easier to explain through its coefficients, and is faster and safer from overfitting.

**D-3. Trade-off.** (`imbalance_comparison.csv`, 478 test rows, cut-off 0.5.) With no correction accuracy is 0.885 but recall is only 0.348; class weighting lifts recall to 0.758 and SMOTE to 0.742, while accuracy falls to 0.791 and 0.793.
The lazy model that predicts "no churn" for everyone already scores 0.862 accuracy, so accuracy is the wrong yardstick here. For a retention call list I would ship class weighting: its numbers are
as good as SMOTE's (F1 0.500 against 0.498) without synthetic rows or an extra library. The cost: precision drops from 0.657 to 0.373, so about 63 of every 100 people called are not churners, and the
predicted probabilities are no longer true probabilities. That is why the churn scores in Part D use the plain model with a threshold chosen by money instead.

**D-4. Trade-off.** (`threshold_table.csv`, `chosen_threshold.json`.) The net-value threshold is 0.30 with INR 27,160; the F1-optimal threshold is 0.25 with INR 26,700 on the 478 test subscribers, so choosing F1 instead
loses INR 460, a small amount because the F1 curve is flat between 0.25 and 0.30 (0.544 at both). With the contact cost doubled to INR 1,000 (`threshold_cost_doubled.csv`), the net value at 0.30 turns negative (INR -7,840)
and the best of the 13 thresholds moves to 0.70 with INR 8,880. That is the edge of the tested grid, so the true optimum may lie above 0.70; the team would contact far fewer, much surer cases.

**D-5.** (`lr_coefficients.csv`, standardised features.) First, `usage_change_pct` has the largest coefficient (-0.94): a subscriber whose data use is falling is the most likely to leave, so I would flag falling-usage subscribers for a retention call each month.
Second, `contract_two-year` (-0.56) and `contract_one-year` (-0.43) lower churn compared with month-to-month, so I would offer month-to-month subscribers a discount for committing to a longer contract. The coefficients do not prove cause:
they describe patterns in this synthetic data, not what would happen if we changed a contract. Also, a usage drop in the last month may be a symptom of leaving already under way, not an early warning, and correlated features such as `tickets_90d` (0.61) and `support_calls_30d` (0.33) share their effect between them.
