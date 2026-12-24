from __future__ import annotations

import threading
import uuid
from typing import Any

import pytest
import redis
from fastapi.testclient import TestClient

from app.circuit_breaker import CircuitBreaker
from app.feature_store import FeatureStore
from app.main import app
from app.model import ModelArtifact
from app.models import TransactionRequest
from tests.conftest import make_payment

URL = "/v1/transactions/score"


def rows(sql: str, *args: Any) -> list[tuple]:
    with app.state.store._pool.connection() as connection:
        return connection.execute(sql, args).fetchall()


class StubClassifier:
    def __init__(self, score: float | None) -> None:
        self.score = score

    def predict_proba(self, _: Any) -> list[list[float]]:
        if self.score is None:
            raise ValueError("broken model")
        return [[1 - self.score, self.score]]


def install_model(score: float | None) -> None:
    app.state.store._model = ModelArtifact(StubClassifier(score), threshold=0.5, version="stub")
    app.state.store._model_breaker = CircuitBreaker(max_duration_seconds=1.0)


def test_health_ready_and_metrics(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"postgres": True, "redis": True}
    assert "fraud_decisions_total" in client.get("/metrics").text


def test_hard_decline(pay) -> None:
    body = pay(amount_minor=200_000)
    assert (body["decision"], body["stage"], body["reasons"]) == ("decline", "rules", ["amount_above_ceiling"])


@pytest.mark.parametrize(("score", "decision"), [(0.9, "review"), (0.1, "approve")])
def test_model_decides_ambiguous_payments(client: TestClient, pay, score: float, decision: str) -> None:
    install_model(score)
    body = pay()
    assert (body["stage"], body["decision"], body["score"]) == ("model", decision, score)
    assert body["model_version"] == "stub"


def test_same_merchant_burst_is_never_waved_through(pay) -> None:
    user = f"u_{uuid.uuid4().hex}"
    decisions = [
        pay(user_id=user, amount_minor=90_000, timestamp=f"2026-08-08T14:00:{i:02d}Z")["decision"] for i in range(9)
    ]
    assert "approve" not in decisions


def test_trusted_user_on_new_device_abroad_is_checked(pay) -> None:
    first = pay(user_id="u_1001", device_id="d_home", timestamp="2026-08-01T10:00:00Z")
    later = pay(user_id="u_1001", device_id="d_other", ip_country="BR", amount_minor=99_000)
    assert first["reasons"] == ["trusted_user"]
    assert later["decision"] == "review"
    assert {"new_device", "new_country"} <= set(later["reasons"])


@pytest.mark.parametrize(
    "bad",
    [
        {"amount_minor": -500}, {"amount_minor": 0}, {"currency": "usd"}, {"ip_country": "USA"}, {"user_id": ""},
        {"timestamp": "2026-08-08T14:00:00"}, {"timestamp": "2999-01-01T00:00:00Z"},
    ],
)
def test_invalid_input_is_rejected(client: TestClient, bad: dict[str, Any]) -> None:
    assert client.post(URL, json=make_payment(**bad)).status_code == 422


def test_retry_returns_the_original_and_is_counted_once(client: TestClient, redis_client: redis.Redis) -> None:
    payment = make_payment()
    answers = [client.post(URL, json=payment).json() for _ in range(5)]
    assert all(answer == answers[0] for answer in answers)
    assert redis_client.hget(f"user:{{{payment['user_id']}}}:spend", "count") == b"1"


def test_reused_key_or_transaction_id_is_rejected(client: TestClient) -> None:
    payment = make_payment()
    assert client.post(URL, json=payment).status_code == 200
    assert client.post(URL, json={**payment, "amount_minor": 1}).status_code == 422
    assert client.post(URL, json={**payment, "idempotency_key": "other-" + uuid.uuid4().hex}).status_code == 422


def test_concurrent_duplicates_create_one_decision(client: TestClient, redis_client: redis.Redis) -> None:
    payment = make_payment(amount_minor=84_900)
    request = TransactionRequest(**payment)
    barrier, answers, errors = threading.Barrier(20), [], []

    def fire() -> None:
        try:
            barrier.wait()
            answers.append(app.state.store.score_transaction(request).model_dump())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=fire) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert len(answers) == 20 and all(answer == answers[0] for answer in answers)
    assert rows("SELECT COUNT(*) FROM decisions WHERE transaction_id = %s", payment["transaction_id"]) == [(1,)]
    assert redis_client.hget(f"user:{{{payment['user_id']}}}:spend", "count") == b"1"


def test_failed_request_can_be_retried(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    payment = make_payment()
    request = TransactionRequest(**payment)
    with monkeypatch.context() as patch:
        patch.setattr(app.state.store, "_decide", lambda _: (_ for _ in ()).throw(RuntimeError("crash")))
        with pytest.raises(RuntimeError):
            app.state.store.score_transaction(request)
    assert client.post(URL, json=payment).status_code == 200


def test_broken_model_falls_back_to_rules(client: TestClient, pay) -> None:
    install_model(None)
    body = pay()
    assert (body["stage"], body["score"], body["decision"]) == ("rules_fallback", None, "review")


def test_redis_outage_degrades_instead_of_failing(client: TestClient, pay) -> None:
    app.state.store._feature_store = FeatureStore(redis.Redis(port=1, socket_connect_timeout=0.1))
    assert (pay()["decision"], pay()["stage"]) == ("review", "degraded")
    assert pay(ip_country="KP")["decision"] == "decline"
    assert client.get("/ready").status_code == 503


def test_audit_row_matches_the_response(pay) -> None:
    body = pay()
    [(decision, features, hits)] = rows(
        "SELECT decision, features, rule_hits FROM decisions WHERE decision_id = %s", body["decision_id"]
    )
    assert (decision, features, hits) == (body["decision"], body["features"], body["reasons"])
