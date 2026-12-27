"""Part D: churn model, leakage check, model comparison, imbalance handling and a rupee-based threshold.
Every random choice uses 42. Input: outputs/subscriber_features.csv, read in file order and never sorted."""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]       # 0.10 ... 0.70
CONTACT_COST, RETAIN_RATE, CUSTOMER_VALUE = 500, 0.35, 4800
OUT = "outputs/"


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


def load():
    df = pd.read_csv(OUT + "subscriber_features.csv")                 # file order = subscriber_id order
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    return df, X, df["churned"]


def net_value(tp, fp, cost=CONTACT_COST):
    return round(tp * RETAIN_RATE * CUSTOMER_VALUE - (tp + fp) * cost, 2)


def main():
    df, X, y = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # 1. split and baseline
    lazy = np.zeros(len(y_te), dtype=int)
    base = {"train_rows": len(X_tr), "test_rows": len(X_te), "train_churners": int(y_tr.sum()),
            "test_churners": int(y_te.sum()), "lazy_accuracy": round(float(accuracy_score(y_te, lazy)), 4),
            "lazy_recall": float(recall_score(y_te, lazy, zero_division=0))}

    # 2. leakage hunt: single-feature AUC, direction free
    scan = df[NUMERIC + ["retention_offer_declined"]].copy()
    scan["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
    rows = []
    for c in NUMERIC + LEAKS:
        a = roc_auc_score(y, scan[c])
        rows.append((c, round(max(a, 1 - a), 4), max(a, 1 - a) >= 0.90))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(OUT + "leakage_scan.csv", index=False)

    X_leak = X.copy()
    X_leak["retention_offer_declined"] = df["retention_offer_declined"]
    X_leak["cancellation_reason"] = scan["cancellation_reason"]
    comp = []
    for name, feats in (("clean", X), ("with_leaks", X_leak)):
        m = pipe(lr()).fit(feats.loc[X_tr.index], y_tr)
        auc = roc_auc_score(y_te, m.predict_proba(feats.loc[X_te.index])[:, 1])
        coef = pd.Series(m[-1].coef_[0], index=feats.columns).abs().sort_values(ascending=False)
        comp.append((name, round(auc, 4), round(coef.iloc[0], 4), round(coef.iloc[1:].median(), 4)))
    pd.DataFrame(comp, columns=["variant", "test_auc", "largest_abs_coefficient",
                                "median_abs_other_coefficients"]).to_csv(OUT + "leakage_model_comparison.csv", index=False)

    # 3. sixteen models, cross-validated on the training rows
    models = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for r in (0.1, 0.5):
        models["gb_lr%s" % r] = GradientBoostingClassifier(learning_rate=r, max_depth=3, n_estimators=100,
                                                           random_state=SEED)
    table = []
    for name, model in models.items():
        r = cross_validate(pipe(model), X_tr, y_tr, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        table.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), auc_m, auc_s, auc_m - 2 * auc_s,
                      auc_m + 2 * auc_s, r["test_accuracy"].mean(), r["train_accuracy"].mean(), r["fit_time"].mean()))
    pd.DataFrame(table, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
                                 "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
                                 "fit_seconds_mean"]).round(4).to_csv(OUT + "model_comparison.csv", index=False)

    # 4. three ways to handle the imbalance, scored on the 478 test rows at 0.5
    imp, sc = SimpleImputer(strategy="median").fit(X_tr), StandardScaler()
    Z_tr = sc.fit_transform(imp.transform(X_tr))
    Z_te = sc.transform(imp.transform(X_te))
    Z_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Z_tr, y_tr)          # training rows only
    base["smote_train_rows"], base["smote_train_churners"] = len(y_sm), int(y_sm.sum())
    imb = []
    for name, model, A, b in (("none", lr(), Z_tr, y_tr), ("class_weight_balanced", lr(class_weight="balanced"), Z_tr, y_tr),
                              ("smote", lr(), Z_sm, y_sm)):
        model.fit(A, b)
        p = model.predict_proba(Z_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        imb.append((name, accuracy_score(y_te, pred), precision_score(y_te, pred, zero_division=0),
                    recall_score(y_te, pred), f1_score(y_te, pred), roc_auc_score(y_te, p)))
    pd.DataFrame(imb, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
        OUT + "imbalance_comparison.csv", index=False)
    with open(OUT + "split_and_baseline.json", "w") as f:
        json.dump(base, f, indent=2)

    # 5. threshold chosen by money (plain logistic regression from the training split)
    plain = pipe(lr()).fit(X_tr, y_tr)
    p_te = plain.predict_proba(X_te)[:, 1]
    yt = y_te.to_numpy()
    trows, doubled = [], []
    for t in THRESHOLDS:
        pred = p_te >= t
        tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
        fn = int((~pred & (yt == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        trows.append((t, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4), net_value(tp, fp)))
        doubled.append((t, net_value(tp, fp, cost=2 * CONTACT_COST)))
    tt = pd.DataFrame(trows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])
    tt.to_csv(OUT + "threshold_table.csv", index=False)
    pd.DataFrame(doubled, columns=["threshold", "net_value_inr_cost_1000"]).to_csv(
        OUT + "threshold_cost_doubled.csv", index=False)
    best = tt.loc[tt["net_value_inr"].idxmax()]                       # first maximum = lowest threshold on a tie
    f1_best = tt.loc[tt["f1"].idxmax()]
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(f1_best["threshold"]),
              "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}
    with open(OUT + "chosen_threshold.json", "w") as f:
        json.dump(chosen, f, indent=2)
    T = chosen["threshold"]

    # 6. coefficients and out-of-fold scores for everyone
    pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0]}).round(4).to_csv(
        OUT + "lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipe(lr()), X, y, cv=cv(), method="predict_proba")[:, 1]
    prob = np.round(oof, 4)
    band = np.where(prob >= T, "High", np.where(prob >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": prob, "risk_band": band}).to_csv(
        OUT + "churn_scores.csv", index=False)
    summary = {"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": T,
               "rows_per_band": {b: int((band == b).sum()) for b in ("High", "Medium", "Low")},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in ("High", "Medium", "Low")}}
    with open(OUT + "churn_scores_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
