from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from app.model import load_model
from scripts.train_model import train

RISKY = {
    "velocity_1h": 9, "velocity_24h": 12, "amount_zscore": 8.0,
    "user_new": False, "merchant_new": True, "device_new": True, "country_new": True,
}
NORMAL = {**RISKY, "velocity_1h": 1, "velocity_24h": 1, "amount_zscore": 0.0, "device_new": False, "country_new": False}


@pytest.fixture(scope="module")
def trained() -> tuple[dict, dict]:
    return train(users=600, seed=1)


def test_trained_model_ranks_risk_and_explains_it(trained, tmp_path: Path) -> None:
    joblib.dump(trained[0], tmp_path / "model.joblib")
    model = load_model(tmp_path / "model.joblib")
    assert model.predict_probability(RISKY) > model.threshold > model.predict_probability(NORMAL)
    assert "device_new" in [factor["feature"] for factor in model.explain(RISKY)]


def test_model_beats_the_rules_alone(trained) -> None:
    report = trained[1]
    assert report["rules_and_model"]["precision"] > 3 * report["rules_only"]["precision"]
    assert report["rules_and_model"]["recall"] > 0.8


def test_model_with_other_features_is_refused(trained, tmp_path: Path) -> None:
    joblib.dump({**trained[0], "feature_order": ["velocity_1h"]}, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="different features"):
        load_model(tmp_path / "old.joblib")


def test_missing_feature_is_an_error(trained, tmp_path: Path) -> None:
    joblib.dump(trained[0], tmp_path / "model.joblib")
    with pytest.raises(KeyError):
        load_model(tmp_path / "model.joblib").predict_probability({"velocity_1h": 1})
