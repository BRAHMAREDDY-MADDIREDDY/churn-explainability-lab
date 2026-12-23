"""Synthetic temporal telecom churn analytics and linear-model explanation."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("tenure_months", "monthly_charge", "support_calls_30d",
            "late_payments_90d", "contract_monthly")


def generate(seed=42, per_cohort=300):
    """Eight disjoint fictional monthly cohorts; outcomes arise after snapshots."""
    if type(seed) is not int or type(per_cohort) is not int or per_cohort < 10:
        raise ValueError("integer seed and at least 10 rows per cohort required")
    rng = random.Random(seed)
    rows = []
    for cohort in range(1, 9):
        for i in range(per_cohort):
            tenure = rng.randint(1, 72)
            charge = round(rng.uniform(20, 100), 2)
            calls = rng.randint(0, 5)
            late = rng.randint(0, 3)
            monthly = int(rng.random() < .48)
            # Hidden label-generating process, not a feature supplied to the model.
            z = -2.7 - .035 * tenure + .027 * (charge - 50) + .42 * calls + .43 * late + .95 * monthly
            probability = 1 / (1 + math.exp(-z))
            rows.append(dict(customer_id=f"SYN-{cohort:02}-{i:04}", cohort=cohort,
                             tenure_months=tenure, monthly_charge=charge,
                             support_calls_30d=calls, late_payments_90d=late,
                             contract_monthly=monthly, churn_30d=int(rng.random() < probability)))
    return rows


def validate(rows):
    if not rows:
        raise ValueError("empty dataset")
    seen = set()
    required = set(FEATURES) | {"customer_id", "cohort", "churn_30d"}
    bounds = {"tenure_months": (1, 120), "monthly_charge": (0, 500),
              "support_calls_30d": (0, 100), "late_payments_90d": (0, 90),
              "contract_monthly": (0, 1)}
    for row in rows:
        if set(row) != required:
            raise ValueError("unexpected or missing schema fields")
        key = row["customer_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("invalid or duplicate customer ID")
        seen.add(key)
        if type(row["cohort"]) is not int or not 1 <= row["cohort"] <= 8:
            raise ValueError("invalid cohort")
        if type(row["churn_30d"]) is not int or row["churn_30d"] not in (0, 1):
            raise ValueError("label must be binary integer")
        for feature in FEATURES:
            value = row[feature]
            lo, hi = bounds[feature]
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"invalid {feature}")
            if feature != "monthly_charge" and type(value) is not int:
                raise ValueError(f"{feature} must be integer")


def split(rows, train_through=5):
    """A full held-out later population, disjoint IDs; no target or ID features."""
    validate(rows)
    if type(train_through) is not int or not 1 <= train_through < 8:
        raise ValueError("invalid temporal cutoff")
    train = [r for r in rows if r["cohort"] <= train_through]
    test = [r for r in rows if r["cohort"] > train_through]
    if not train or not test:
        raise ValueError("empty train or test")
    if len({r["churn_30d"] for r in train}) != 2 or len({r["churn_30d"] for r in test}) != 2:
        raise ValueError("train and test must each contain both classes")
    return train, test


def matrix(rows):
    return np.array([[r[f] for f in FEATURES] for r in rows], dtype=float), np.array([r["churn_30d"] for r in rows])


def metrics(model, x, y):
    prob = model.predict_proba(x)[:, 1]
    pred = (prob >= .5).astype(int)
    return {k: round(float(v), 6) for k, v in {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
    }.items()}


def explain(model, feature_values):
    """Exact additive linear log-odds contributions, not SHAP or causal effects."""
    scaler, lr = model.steps[0][1], model.steps[1][1]
    standardized = scaler.transform([feature_values])[0]
    contributions = lr.coef_[0] * standardized
    intercept = float(lr.intercept_[0])
    logit = intercept + float(contributions.sum())
    prob = 1 / (1 + math.exp(-logit))
    return {"intercept_log_odds": intercept, "feature_log_odds": dict(zip(FEATURES, contributions.tolist())),
            "log_odds": logit, "probability": prob}


def run(seed=42, per_cohort=300):
    rows = generate(seed, per_cohort)
    train, test = split(rows)
    x_train, y_train = matrix(train)
    x_test, y_test = matrix(test)
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    # Scaling and learning are fit only on historical cohorts.
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=1000))
    model.fit(x_train, y_train)
    importance = permutation_importance(model, x_test, y_test, scoring="roc_auc",
                                       n_repeats=5, random_state=seed)
    return {
        "provenance": "AI-assisted educational prototype; fictional simulated data only",
        "seed": seed,
        "train": {"cohorts": [1, 2, 3, 4, 5], "rows": len(train), "positive_rate": float(y_train.mean())},
        "test": {"cohorts": [6, 7, 8], "rows": len(test), "positive_rate": float(y_test.mean())},
        "threshold": .5,
        "baseline_dummy_prior": metrics(baseline, x_test, y_test),
        "logistic_regression": metrics(model, x_test, y_test),
        "permutation_roc_auc_decrease_mean": dict(zip(FEATURES, importance.importances_mean.tolist())),
        "first_test_example": {"inputs": {f: float(x_test[0, i]) for i, f in enumerate(FEATURES)},
                               "explanation": explain(model, x_test[0])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-cohort", type=int, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = json.dumps(run(args.seed, args.per_cohort), indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(result, encoding="utf-8")
        else:
            print(result, end="")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
