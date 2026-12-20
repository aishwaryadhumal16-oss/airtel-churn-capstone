"""Part C: statistical evidence on the closed tickets of data/clean/tickets.csv. Writes the files under outputs/."""
import json

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)      # keeps the row order of the file


def describe(x, out):
    r = lambda v: round(float(v), 4)
    d = [("n", len(x)), ("mean", r(x.mean())), ("median", r(x.median())), ("std_sample", r(x.std(ddof=1))),
         ("std_population", r(x.std(ddof=0))), ("skew", r(x.skew())), ("q1", r(x.quantile(0.25))),
         ("q3", r(x.quantile(0.75)))]
    pd.DataFrame(d, columns=["metric", "value"], dtype=object).to_csv(out + "descriptives.csv", index=False)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv(out + "outliers.csv", index=False)


def tvd(sample, pop):
    a = sample["city"].value_counts(normalize=True)
    b = pop["city"].value_counts(normalize=True)
    cities = a.index.union(b.index)
    return 0.5 * float((a.reindex(cities, fill_value=0) - b.reindex(cities, fill_value=0)).abs().sum())


def sampling(df, out):
    srs = df.sample(400, random_state=7)
    strat = df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7)
    conv = df.sort_values(["city", "ticket_id"]).head(400)
    mu = df["resolution_hours"].mean()
    rows = [(name, len(s), abs(s["resolution_hours"].mean() - mu), tvd(s, df))
            for name, s in (("srs", srs), ("stratified", strat), ("convenience", conv))]
    pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).round(4).to_csv(out + "sampling.csv", index=False)

    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    emp = means.std(ddof=1)
    clt = {"empirical_sd_of_means": round(float(emp), 4), "theoretical_se": round(float(se), 4),
           "ratio": round(float(emp / se), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open(out + "clt.json", "w") as f:
        json.dump(clt, f, indent=2)


def t_two_sided(t, df):
    return float(2 * stats.t.sf(abs(t), df))


def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, out):
    x = df["resolution_hours"].to_numpy()
    rows = []
    # T1 one-sample
    n = len(x)
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p = t_two_sided(t1, n - 1)
    rows.append(("T1", "mean resolution time = 24 hours (one-sample, two-sided)", t1, n - 1, p))
    # T2 weekday vs weekend (Welch standard error, df = n1 + n2 - 2 by the brief's simplification)
    wk = pd.to_datetime(df["created_at"]).dt.dayofweek < 5
    a, b = x[wk.to_numpy()], x[~wk.to_numpy()]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df2 = len(a) + len(b) - 2
    rows.append(("T2", "weekday mean = weekend mean (two-sample)", t2, df2, t_two_sided(t2, df2)))
    # T3 paired, agents before and after the training
    ag = pd.read_csv("data/agents.csv")
    d = (ag["hours_before"] - ag["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rows.append(("T3", "mean difference before - after = 0 (paired, 30 agents)", t3, len(d) - 1, t_two_sided(t3, len(d) - 1)))
    # T4 one-way ANOVA across the four metro cities
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "equal mean resolution time in the four metro cities (one-way ANOVA)", f, len(METROS) - 1, float(p4)))
    # T5 chi-square: city against channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "channel mix does not depend on city (chi-square independence)", chi2, int(dof), float(p5)))
    res = pd.DataFrame([(i, d_, round(float(s), 4), int(dfv), p, decision(p)) for i, d_, s, dfv, p in rows],
                       columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    res.to_csv(out + "hypothesis_tests.csv", index=False)


def intervals_and_errors(df, out):
    rows = []
    for c in METROS:
        v = df.loc[df["city"] == c, "resolution_hours"]
        n, m, s = len(v), v.mean(), v.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, m, m - half, m + half))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(4).to_csv(
        out + "confidence_intervals.csv", index=False)

    values = df["resolution_hours"].to_numpy()
    rates = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)                        # fresh generator for every scenario
        crit = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > crit
        rates.append((true_mean, size, rejected / 2000))
    pd.DataFrame(rates, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        out + "error_rates.csv", index=False)


def main():
    out = "outputs/"
    df = load_closed()
    describe(df["resolution_hours"], out)
    sampling(df, out)
    hypothesis_tests(df, out)
    intervals_and_errors(df, out)


if __name__ == "__main__":
    main()
