"""Calibrated churn prediction on an independently generated fictional dataset."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["months_active", "monthly_fee", "service_calls", "usage_change"]
CATEGORICAL = ["plan", "region_group"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42

def synthetic_data(n=4000, seed=SEED):
    """Independent fictional service subscriptions; no names, IDs, or imported records."""
    rng = np.random.default_rng(seed)
    months = rng.integers(1, 73, n)
    fee = rng.uniform(10, 90, n).round(2)
    calls = rng.poisson(1.5, n)
    usage = rng.normal(0, 1, n)
    plan = rng.choice(["basic", "plus", "premium"], n)
    region = rng.choice(["group_a", "group_b", "group_c"], n)
    score = -1.8 - 0.023 * months + 0.02 * fee + 0.45 * calls - 0.85 * usage + 0.35 * (plan == "basic")
    p = 1 / (1 + np.exp(-score))
    y = rng.binomial(1, p)
    data = pd.DataFrame(dict(months_active=months, monthly_fee=fee, service_calls=calls,
                             usage_change=usage, plan=plan, region_group=region))
    data.loc[rng.choice(n, n // 20, replace=False), "monthly_fee"] = np.nan
    data.loc[rng.choice(n, n // 20, replace=False), "plan"] = np.nan
    return data, pd.Series(y, name="churn")

def build_pipeline():
    transformer = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ], remainder="drop")
    # Class weighting is intentionally illustrative: it makes PR discrimination
    # reasonable but can shift the raw estimated probabilities.
    return Pipeline([("transform", transformer),
                     ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])

def split_data(x, y, seed=SEED):
    return train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)

def fit_models(x_train, y_train):
    # Both preprocessing and classification are refitted *within* calibration
    # training folds. The held-out test set cannot influence model fitting.
    base = build_pipeline().fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(
        estimator=build_pipeline(), method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    ).fit(x_train, y_train)
    return base, calibrated

def metrics(y_true, probabilities):
    truth, predicted = calibration_curve(y_true, probabilities, n_bins=10, strategy="uniform")
    return {"roc_auc": float(roc_auc_score(y_true, probabilities)),
            "brier": float(brier_score_loss(y_true, probabilities)),
            "log_loss": float(log_loss(y_true, probabilities)),
            "reliability_curve": [{"mean_predicted": float(p), "observed_rate": float(t)}
                                  for t, p in zip(truth, predicted)]}

def experiment(n=4000):
    x, y = synthetic_data(n)
    x_train, x_test, y_train, y_test = split_data(x, y)
    base, calibrated = fit_models(x_train, y_train)
    reports = {
        "dataset": "independently generated synthetic subscriptions",
        "random_seed": SEED,
        "train_rows": len(x_train), "test_rows": len(x_test),
        "train_positive_rate": float(y_train.mean()), "test_positive_rate": float(y_test.mean()),
        "uncalibrated": metrics(y_test, base.predict_proba(x_test)[:, 1]),
        "sigmoid_calibrated": metrics(y_test, calibrated.predict_proba(x_test)[:, 1]),
        "constant_baseline": metrics(y_test, np.repeat(y_train.mean(), len(y_test))),
    }
    return reports

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", type=Path, help="Optional output for reliability plot (synthetic data only)")
    args = parser.parse_args()
    report = experiment()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], "--", label="Ideal")
        for name in ("uncalibrated", "sigmoid_calibrated", "constant_baseline"):
            points = report[name]["reliability_curve"]
            ax.plot([p["mean_predicted"] for p in points],
                    [p["observed_rate"] for p in points], marker="o", label=name)
        ax.set(xlabel="Mean predicted probability", ylabel="Observed churn rate", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        plt.close(fig)

if __name__ == "__main__":
    main()
