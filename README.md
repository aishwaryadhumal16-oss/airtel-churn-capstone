# Airtel Care and Retention Desk: churn model and grounded care assistant

All data is synthetic (see `generate\_data.py`). Money is in INR. Status: **Parts A to E complete.**

## How to run

Python 3.12 or newer, from the repository root, in this order:

```
pip install -r requirements.txt
python generate\_data.py          # prints 2450 3582 8 30 16 40 14 and writes eight files into data/
python part\_a\_ingest.py          # fetches tickets through mock\_api.py, writes outputs/ingest\_report.json
python part\_a\_clean.py           # audit, validation, cleaning, imputation experiment (also re-runs the ingest)
python build\_db.py               # builds data/care.db (git-ignored), db\_counts.csv, constraint\_tests.csv
python run\_queries.py            # runs the nine queries in queries.sql into outputs/sql\_<name>.csv
python part\_b\_reconcile.py       # pandas and DuckDB checks, engine timings, copies q09 to outputs/subscriber\_features.csv
python part\_c\_stats.py           # descriptives, outliers, sampling, CLT, five tests, intervals, error rates
pytest -q tests/test\_charts.py > outputs/pytest\_charts.txt    # chart contract tests (pytest.ini sets pythonpath = .)
python part\_d\_model.py           # leakage scan, 16-model comparison, imbalance, threshold by rupees, churn scores
python part\_e\_extract.py         # E1: validated extraction at max\_attempts 1, 2, 3
python rag.py                    # E2: retrieval grid, choice, prompt ablation
python guards.py                 # E3: guard results and rate limiter
pytest -q tests/test\_app.py > outputs/pytest\_app.txt          # E4: console tests (streamlit AppTest, offline)
python part\_e\_queue.py           # E5: priority queues and their evaluation
streamlit run app.py             # optional: open the care console locally (no key, no network)
```

No key is needed: the ticket
service and the language/embedding models are the provided offline stand-ins. `CARE\_API\_TOKEN` is optional and
defaults to the public `demo-key`.





## Part A answers





A-1: Three main data problems

The three biggest problems were duplicate records, missing tenure values, and missing monthly charges. Duplicate records can make some customers appear more than once(30 exact duplicate rows and 20 older copies of the same customer,96 bad tenure values, 68 bad charges), which can give the churn model the wrong idea about customer behaviour.The same customer can land in both the training and test data, which makes the model look better than it is Missing or incorrect tenure can affect how long the model thinks a customer has been with the company, while missing charges can lead to wrong conclusions about customer spending and churn patterns. That's why I cleaned these issues before using the data for modelling.



A-2: Imputation test

I tested three methods to fill in missing charges and found that using the median charge based on each plan worked best.200 charges hidden on purpose, so the INR 50 against INR 190 comparison is measured, not assumed.Its average error was around INR 50, compared to around INR 190 for the other methods, so it gave much more accurate results. The other methods might work better if charges were not strongly related to the customer's plan or if there wasn't enough data for each plan.







## Part B answers





B-1: Which tool would you use for 100 million rows?

For handling 100 million rows, I would prefer DuckDB because it is designed to work efficiently with large amounts of data.it is built for large analysis and uses many CPU cores. pandas needs all the data in memory, and SQLite works on one core. However, the timing results from our small dataset are not enough to prove which tool is faster for such a large dataset. For q07, SQLite took 0.0051 s, pandas 0.0054 s and DuckDB 0.0197 s. DuckDB was actually slowest on this tiny table, which is exactly why those timings can't prove anything about 100 million rows. In q05, UNION ALL returned 1,501 records, while UNION returned 1,261 because UNION removes duplicate records. This shows why choosing the right query and tool is important when working with large datasets. UNION ALL is for counting events or rows. UNION is for counting unique people. Add that the 240 gap is the customers with both ticket types.



B-2: Five rejected inserts

1\. Unknown plan: Stops a subscriber from being linked to a plan that does not exist, avoiding incorrect customer records.    Without the rule, that customer would silently drop out of the plan-level revenue and churn numbers

2\. Duplicate subscriber ID: Prevents two subscribers from having the same ID, which could create confusion when accessing customer details. The customer's tickets and usage would be counted twice.

3\. Reused phone number: Ensures every subscriber has a unique phone number and avoids mixing up customer information. The team could call the wrong person.

4\. Missing name: Prevents subscriber records from being saved without a name, keeping important customer details complete. A call-list row with nobody to ask for.

5\. Ticket for customer S9999: Stops tickets from being linked to customers who do not exist, avoiding incorrect ticket records. The ticket counts would no longer add up.









## Part C answers



C-1: Five hypothesis tests

1\. T1 (H0 mean = 24, H1 mean ≠ 24) Average resolution time: This test checks whether the average resolution time is 24 hours. The average was 26.07 hours, so the company is not meeting its 24-hour promise.



2\. T2 – Weekday vs weekend: This test compares resolution times on weekdays and weekends. There was no significant difference between the two.



3\. T3 – Before and after training: A paired test is used because the same 30 agents were checked before and after training. The results show that agents became faster by 2.47 hours after training.



4\. T4: ANOVA says some city differs but not which one – Comparison between four cities: ANOVA is used because it compares average resolution times across more than two groups. The results show a difference between cities, with Hyderabad having the highest average of 30.1 hours.



5\. T5 – Ticket channel and city: The chi-square test checks whether ticket channels depend on the city. The result shows that there is a significant relationship between them (the channel mix (app, call or store) differs by city).





C-2: False alarms, power and cost

The false-alarm rates were 0.0685 at 40 tickets, 0.0555 at 160, which are close to the expected 5% level. At 28 hours, the test power was 0.26 with 40 tickets and 0.8915 with 160 tickets. Using 160 tickets means reviewing 120 extra tickets, but it gives a much better chance of detecting a real problem. 160 tickets is four times the review effort.





C-3: Three charts

1\. Bar chart: For managers, this chart compares average resolution times across cities and shows that Hyderabad is the slowest at 30.1 hours. A bar chart makes city comparisons easy. Hyderabad is 6.6 hours slower than Bengaluru.



2\. Histogram: For the support team, this chart shows how ticket resolution times are distributed, with an average of 26.07 hours and a median of 21.9 hours. A histogram helps show the spread and identify unusually long resolution times. Half of the 3,492 tickets finish within 21.9 hours, but the tail runs to 194.



3\. Correlation heatmap: For the analysis team, this chart shows how different numerical variables are related. A heatmap makes it easier to spot strong and weak relationships using colours. usage\_change\_pct has the strongest link to churn (r = −0.30).



C-4: Outlier rule

I would use the IQR rule because it identifies unusually long resolution times without depending too much on the average. With the stricter setting, it flags 34 tickets, while the medium and looser settings flag 160 and 254 tickets. The stricter 3.0 rule misses 126 of them and the looser 1.0 rule adds 94 tickets to review. The z-score rule flags 64.







## Part D answers





**D-1: Data leakage**

**The two columns causing data leakage are retention\_offer\_declined and cancellation\_reason. Single-column scores of 0.923 and 1.000, and a model AUC of 1.000 with the leaks against 0.860 without. These columns reveal information that is only available when or after a customer decides to leave, so the model gets information it would not have in advance. To prevent this, I would check that all model inputs are available before the prediction is made.**



**D-2: Model selection3**

**I would choose Logistic Regression because it performed well, with an AUC of 0.878, and did not show signs of overfitting. I would reject unlimited decision trees and large random forests because they memorise the training data, with training accuracy close to 1.0, but perform worse on new customers. A model should work well on unseen data, not just the data used for training.**

**Rejected models - dt\_entropy (training accuracy 1.000, but 0.842 on unseen folds, and CV AUC 0.671) and rf\_100 (training accuracy 0.9999, CV AUC 0.851).**



**D-3: Handling class imbalance**

**I tried three methods to handle the imbalance:**



**No correction (recall 0.348, accuracy 0.885)**

**Class weighting (recall 0.758, accuracy 0.791)**

**SMOTE (recall 0.742, accuracy 0.793), which creates synthetic extra churn examples in the training data only**



**I chose class weighting because it increased recall from 0.348 to 0.758, meaning the model could identify more customers likely to leave. The downside is lower overall accuracy and more calls to customers who might not actually leave. Recall rose by about 0.41, accuracy fell from 0.885 to 0.791, and precision fell to 0.373, so about 63 of every 100 people called wouldn't have left.**



**D-4: Choosing the best threshold**

**The 0.30 threshold gives a profit of INR 27,160, while the 0.25 threshold gives INR 26,700. The difference is INR 460, so the 0.30 threshold is the better choice. If the cost of each call increases to INR 1,000, the best threshold moves to 0.70 because calling fewer customers becomes more profitable. INR 1,000 per call, calling at 0.30 would lose INR 7,840, and the best of the tested thresholds is 0.70 at INR 8,880. That is the edge of the tested range, so the true best could be higher.**



**D-5: Business actions from model results**

**1. Falling customer usage: Usage has a coefficient of −0.94, making it an important warning sign. The company should contact customers whose usage is dropping and understand their problems.**



**2. High monthly charges: Charges have a coefficient of +0.90, which suggests that customers paying more may have a higher chance of leaving. The company could offer suitable plans or discounts to these customers.**



**The coefficients show relationships between customer behaviour and churn, but they do not prove that these factors directly cause customers to leave. Drop in usage could mean the customer is already leaving, so it may not be an early warning.**







## Part E answers





**E-1: Ticket extraction**

**The first attempt successfully extracted information from 230 out of 300 tickets. The second attempt increased this number to 293, so it helped recover 63 more tickets. The third attempt did not improve the result, so I decided to use two attempts. The third attempt costs 0.023 more calls per ticket and 4,681 more characters and buys nothing, because the 7 failing tickets never return JSON at all. The second attempt costs about 27% more prompt text for 63 more accepted tickets. The remaining 7 tickets need to be checked manually because they did not return valid JSON.**

**Cleaning the text by removing extra spaces and unnecessary exclamation marks also reduced prompt size by 7.41%.**





**E-2: Answering questions from articles**

**I used article chunks and selected the top 3 matches with a threshold of 0.30. This gave no wrong answers. Wrong answers fall from 3 to 1 to 0 as the threshold goes from 0.15 to 0.25 to 0.30, and over-refusals rise from 8 to 11. Windows with k=3 gave 9 wrong answers. Only 21 of 30 questions get the right article ranked first. But the assistant answered only 19 out of 30 questions that could have been answered. A higher threshold makes answers more reliable but also increases the number of questions where the assistant says it does not know.**

**Smaller text windows sometimes gave up to 9 wrong answers because they did not provide enough context. Word matching also has limitations because it compares similar words rather than understanding their actual meaning. For example, it may not understand that "leftover" and "unused" mean something similar.**





**E-3: Safety rules (Guard rails)**

**Blank messages: Blocks empty messages, but it cannot stop unclear messages that contain some text.**

**Long messages: Blocks messages that exceed the allowed length, but shorter harmful messages can still pass.**

**Suspicious messages: Blocks attempts to misuse or manipulate the assistant, but some new types of attacks may not be detected.** 

**Spam messages: Blocks 8 or more of the same character in a row or unwanted messages, but genuine repeated customer questions may also get blocked. it allows 10 calls per 60 seconds, which stops floods, but someone using many sessions gets past it.**

**The data-not-instruction rule took injections obeyed from 4 to 0, and the fallback sentence took hallucinations from 16 to 0.**




**E-4: Priority queue**

**The risk-aware queue helps identify customers who are more likely to leave by considering both ticket urgency and churn risk. It increased the churn rate among the selected tickets to 60.9%, compared to 12% in the normal group. However, it can push urgent tickets from low-risk customers further down the queue. I would use the urgency-only queue when the main priority is solving serious customer problems quickly, regardless of their chances of leaving. The lift is 4.39, and the 17 Low-band tickets in the urgency-only queue are the ones pushed down.**















## Trade-off ledger

|Answer|Alternatives compared|Measured numbers and file|Choice|What it costs|
|-|-|-|-|-|
|A-2|Global mean, global median, median within plan|MAE INR 194.38, 187.15, 50.25 (`outputs/imputation\_experiment.csv`)|Median within plan|Needs a valid `plan\_id`; the global median is steadier when plan is missing or a plan is tiny|
|B-1|SQLite, pandas, DuckDB (q07, q08); UNION ALL against UNION|q07 0.0051, 0.0054, 0.0197 s; q08 0.0189, 0.0347, 0.0252 s (`outputs/engine\_comparison.csv`); 1,501 against 1,261 (`outputs/sql\_q05\_set\_operations.csv`)|DuckDB for 100 million rows; UNION for distinct subscribers|Timings come from a few thousand rows and do not prove the choice; a new dependency|
|C-2|40 against 160 tickets per study|Type I 0.0685 and 0.0555; power at 28 hours 0.26 and 0.8915 (`outputs/error\_rates.csv`)|160 tickets|120 more tickets to review per study (four times the effort)|
|C-4|IQR 1.0, 1.5, 3.0 and z-score 3|254, 160, 34 and 64 flagged (`outputs/outliers.csv`)|IQR 1.5 (160 tickets)|A stricter rule misses 126 tickets; a looser one adds 94 tickets of review work|
|D-2|16 model settings|CV AUC: logistic regression 0.878, rf\_100 0.851, dt\_entropy 0.671; train accuracy 0.902, 0.9999, 1.000 (`outputs/model\_comparison.csv`)|Logistic regression|Linear only; gb\_lr0.1 (0.870) is within one standard deviation|
|D-3|No correction, class weight, SMOTE|Recall 0.348, 0.758, 0.742; accuracy 0.885, 0.791, 0.793 (`outputs/imbalance\_comparison.csv`)|Class weighting for raising recall (scores shipped use the plain model and the money threshold)|Precision 0.373 and accuracy down 0.094; weighted probabilities are not true probabilities|
|D-4|F1-optimal against net-value threshold; contact cost INR 500 against 1,000|INR 26,700 at 0.25 against 27,160 at 0.30; at INR 1,000 the best is 0.70 with INR 8,880 (`outputs/chosen\_threshold.json`, `outputs/threshold\_cost\_doubled.csv`)|Threshold 0.30|Depends on assumed economics (35% retained, INR 4,800); the grid ends at 0.70|
|E-1|`max\_attempts` 1, 2, 3|Accepted 230, 293, 293; mean attempts 1.0, 1.2333, 1.2567; prompt characters 171,869, 217,872, 222,553 (`outputs/extraction\_tradeoff.csv`)|2 attempts|About 27% more prompt characters; 7 tickets still fail and need a human route|
|E-2|Article against window chunks, k 1 and 3, thresholds 0.15 to 0.40|Article, k=3, 0.30: 19 correct, 0 wrong, 11 over-refusals; window k=3 up to 9 wrong (`outputs/retrieval\_eval.csv`, `outputs/rag\_choice.json`)|Article chunks, k=3, threshold 0.30|11 of 30 answerable questions get the fallback; top-1 hit rate only 0.70|
|E-4|Urgency-only against risk-aware queue|Churn rate 0.12 against 0.6087, lift 4.39, 17 Low-band tickets pushed down (`outputs/queue\_evaluation.json`)|Risk-aware queue|Urgent tickets of low-risk customers wait longer; depends on the churn model|

## 

## 

## Decision memo





For the care team (all data is synthetic; the language and embedding models are rule-based stand-ins). **Model:** logistic regression, trained without the two columns recorded at cancellation, which leak (test AUC 1.000 with them, 0.860 without); out-of-fold AUC 0.873.
**Threshold:** contact subscribers with churn probability of at least 0.30; on the 478 test subscribers this nets INR 27,160, INR 460 more than the F1-optimal 0.25. High-band subscribers (352 of 2,388) churn at 56%, the Low band at 4.7%.
**Queue:** risk-aware ordering puts 23 subscribers in the top 25 urgent tickets with a 60.9% churn rate (lift 4.39 over 13.9%), against 12% for urgency alone. **Extraction:** `max\_attempts` 2 accepts 293 of 300 tickets; the 7 unreadable ones go to a person.
**Assistant:** article chunks, top 3, similarity cut-off 0.30 give no wrong answers on 40 test questions but answer only 19 of 30 answerable ones. **Risks:** (1) synthetic data and stand-in models mean none of this shows real-customer performance; (2) the money result rests on assumed economics (35% retained, INR 4,800 value, INR 500 a call), and at INR 1,000 a call the best threshold jumps to 0.70, the edge of the grid;
(3) risk-aware ordering delays urgent tickets of Low-band customers, and a usage drop may mean the customer is already leaving.

