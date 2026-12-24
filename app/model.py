from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.features import FEATURE_ORDER


@dataclass(frozen=True)
class ModelArtifact:
    classifier: Any
    threshold: float
    version: str
    feature_order: tuple[str, ...] = FEATURE_ORDER

    def _vector(self, features: dict[str, Any]) -> np.ndarray:
        # A missing feature is a bug, not a zero, so let KeyError surface. The
        # circuit breaker turns it into a rules-only decision.
        return np.array([[float(features[name]) for name in self.feature_order]])

    def predict_probability(self, features: dict[str, Any]) -> float:
        return float(self.classifier.predict_proba(self._vector(features))[0][1])

    def explain(self, features: dict[str, Any], top: int = 3) -> list[dict[str, Any]]:
        """Features that pushed the score up, as log-odds against an average transaction."""
        steps = getattr(self.classifier, "named_steps", None)
        if not steps or "scale" not in steps or not hasattr(steps.get("model"), "coef_"):
            return []
        contributions = steps["scale"].transform(self._vector(features))[0] * steps["model"].coef_[0]
        ranked = sorted(zip(self.feature_order, contributions), key=lambda item: item[1], reverse=True)
        return [{"feature": name, "impact": round(float(value), 3)} for name, value in ranked[:top] if value > 0]


def load_model(path: str | Path) -> ModelArtifact:
    # joblib files can run code when loaded. Only load artifacts you trained.
    artifact = joblib.load(Path(path))
    if isinstance(artifact, dict):
        artifact = ModelArtifact(**{**artifact, "feature_order": tuple(artifact["feature_order"])})
    if not isinstance(artifact, ModelArtifact):
        raise TypeError("loaded model artifact must be a ModelArtifact or dict")
    if artifact.feature_order != FEATURE_ORDER:
        raise ValueError("model was trained on different features; run scripts/train_model.py again")
    return artifact
