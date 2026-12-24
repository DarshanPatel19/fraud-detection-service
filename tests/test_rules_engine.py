from __future__ import annotations

from app.rules import RulesEngine


def test_blocked_country_declines() -> None:
    engine = RulesEngine()
    request = {"transaction_id": "t1", "ip_country": "IR", "amount_minor": 100}
    features = {}
    res = engine.evaluate(request, features)
    assert res["decision"] == "decline"
    assert "blocked_country" in res["reasons"]


def test_small_amount_approves() -> None:
    engine = RulesEngine()
    request = {"transaction_id": "t2", "ip_country": "US", "amount_minor": 10}
    features = {"velocity_1h": 1, "device_new": False}
    res = engine.evaluate(request, features)
    assert res["decision"] == "approve"
    assert "small_amount" in res["reasons"]


def test_velocity_flag() -> None:
    engine = RulesEngine()
    request = {"transaction_id": "t3", "ip_country": "US", "amount_minor": 5000}
    features = {"velocity_1h": 6}
    res = engine.evaluate(request, features)
    assert res["stage"] == "model"
    assert "velocity_1h_exceeded" in res["reasons"]


def test_small_amount_needs_calm_velocity() -> None:
    res = RulesEngine().evaluate({"amount_minor": 10}, {"velocity_1h": 6, "device_new": False})
    assert res["stage"] == "model"


def test_every_flag_is_reported() -> None:
    features = {"velocity_1h": 6, "amount_zscore": 4.0, "merchant_new": True, "device_new": True, "country_new": True}
    res = RulesEngine().evaluate({"amount_minor": 5000, "ip_country": "GB"}, features)
    assert len(res["reasons"]) == 5
