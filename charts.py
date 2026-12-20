"""Three chart functions that each return a matplotlib Figure. They never save a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars (for the care operations manager)."""
    t = _closed(tickets)
    means = t[t["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    top, low = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(means.index, means.values, color="#4c72b0")
    for b, v in zip(bars, means.values):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.1f" % v, ha="center", va="bottom")
    ax.set_ylim(0, float(means.max()) * 1.15)                 # bars always start at zero
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s tickets take %.1f hours on average, %.1f more than %s"
                 % (top, means.max(), means.max() - means.min(), low))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (for the care team lead who sets the service promise)."""
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x, bins=30, color="#55a868")
    ax.axvline(x.median(), color="black", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Half of %d closed tickets finish within %.1f hours, but a long tail runs to %.0f"
                 % (len(x), x.median(), x.max()))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric feature columns (for the data science and retention team)."""
    corr = features.select_dtypes("number").corr()
    # strongest link to churn among the columns known before the subscriber leaves
    # (retention_offer_declined is recorded at cancellation, a leak, so it is not named in the title)
    cand = corr["churned"].drop(["churned", "retention_offer_declined"]).abs()
    best = cand.idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7})
    ax.set_title("%s has the strongest pre-cancellation link to churn (r = %.2f)" % (best, corr.loc[best, "churned"]))
    return fig
