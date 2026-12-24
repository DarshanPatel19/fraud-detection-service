"""Train the fraud model and report how the whole system performs.

Run with: python -m scripts.train_model
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.features import FEATURE_ORDER
from app.rules import RulesEngine
from scripts.simulate import add_features, simulate


def evaluate(alerts: np.ndarray, fraud: np.ndarray) -> dict[str, float]:
    caught = int((alerts & fraud).sum())
    return {
        "recall": round(caught / max(int(fraud.sum()), 1), 3),
        "precision": round(caught / max(int(alerts.sum()), 1), 3),
        "alert_rate": round(float(alerts.mean()), 4),
    }


def train(users: int = 3000, review_budget: float = 0.01, seed: int = 42) -> tuple[dict, dict]:
    events = simulate(users=users, seed=seed)
    features = add_features(events)
    engine = RulesEngine()
    ruled = [
        engine.evaluate(
            {
                "user_id": e.user_id, "amount_minor": e.amount_minor, "merchant_id": e.merchant_id,
                "device_id": e.device_id, "ip_country": e.ip_country,
            },
            f,
        )
        for e, f in zip(events, features)
    ]

    X = np.array([[float(f[name]) for name in FEATURE_ORDER] for f in features])
    kinds = np.array([e.fraud for e in events])
    fraud = kinds != ""
    to_model = np.array([r["stage"] == "model" for r in ruled])
    declined = np.array([r["decision"] == "decline" for r in ruled])

    # Split by time, never at random: the model must not learn from the future.
    # The first tenth only warms up user histories.
    n = len(events)
    position = np.arange(n)
    fit = (position >= n * 0.1) & (position < n * 0.6)
    tune = (position >= n * 0.6) & (position < n * 0.8)
    test = position >= n * 0.8

    # Train on what the model will see in production: traffic the rules pass on.
    linear = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]).fit(X[fit & to_model], fraud[fit & to_model])
    boosted = HistGradientBoostingClassifier(random_state=seed).fit(X[fit & to_model], fraud[fit & to_model])

    # Pick the threshold on the tuning period, from what a review team can handle.
    tune_scores = np.sort(linear.predict_proba(X[tune & to_model])[:, 1])[::-1]
    capacity = min(max(int(review_budget * tune.sum()), 1), len(tune_scores) - 1)
    threshold = float(tune_scores[capacity])

    scores = np.zeros(n)
    scores[to_model] = linear.predict_proba(X[to_model])[:, 1]
    alerts = declined | (to_model & (scores >= threshold))
    rules_only = declined | np.array([r["decision"] == "review" for r in ruled])
    held_out = test & to_model

    report = {
        "transactions": n,
        "fraud_rate": round(float(fraud.mean()), 4),
        "test_transactions": int(test.sum()),
        "test_fraud": int(fraud[test].sum()),
        "review_budget": review_budget,
        "threshold": round(threshold, 4),
        "pr_auc": {
            "baseline_random": round(float(fraud[held_out].mean()), 3),
            "logistic_regression": round(float(average_precision_score(fraud[held_out], scores[held_out])), 3),
            "gradient_boosting": round(
                float(average_precision_score(fraud[held_out], boosted.predict_proba(X[held_out])[:, 1])), 3
            ),
        },
        "rules_only": evaluate(rules_only[test], fraud[test]),
        "rules_and_model": evaluate(alerts[test], fraud[test]),
        "recall_by_type": {
            kind: evaluate(alerts[test & (kinds == kind)], fraud[test & (kinds == kind)])["recall"]
            for kind in sorted(set(kinds[test]) - {""})
        },
    }
    weights = np.concatenate([linear["model"].coef_[0], linear["scale"].mean_, [threshold]])
    version = "lr-" + hashlib.sha256(np.round(weights, 6).tobytes()).hexdigest()[:8]
    artifact = {
        "classifier": linear, "threshold": threshold, "version": version, "feature_order": list(FEATURE_ORDER),
    }
    return artifact, {"version": version, **report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud model on simulated traffic")
    parser.add_argument("--users", type=int, default=3000)
    parser.add_argument("--review-budget", type=float, default=0.01, help="share of traffic people can review")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("model_artifact.joblib"))
    args = parser.parse_args()

    artifact, report = train(args.users, args.review_budget, args.seed)
    joblib.dump(artifact, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
