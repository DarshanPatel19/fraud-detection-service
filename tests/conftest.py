from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import redis
from fastapi.testclient import TestClient

# Redis database 15 is flushed between tests, so never point it at real data.
os.environ["REDIS_DB"] = "15"
os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/fraud")

from app.main import app  # noqa: E402


def make_payment(**overrides: Any) -> dict[str, Any]:
    return {
        "transaction_id": f"txn_{uuid.uuid4().hex}",
        "idempotency_key": uuid.uuid4().hex,
        "user_id": f"u_{uuid.uuid4().hex}",
        "amount_minor": 5000,
        "currency": "USD",
        "merchant_id": "m_1",
        "merchant_category": "electronics",
        "device_id": "d_1",
        "ip_country": "US",
        "timestamp": "2026-08-08T14:00:00Z",
        **overrides,
    }


@pytest.fixture
def redis_client() -> Iterator[redis.Redis]:
    client = redis.Redis(host=os.environ.get("REDIS_HOST", "127.0.0.1"), db=15)
    client.flushdb()
    yield client
    client.flushdb()


@pytest.fixture
def client(redis_client: redis.Redis, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The service with no model; tests that need one install a stub."""
    monkeypatch.setenv("MODEL_ARTIFACT_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def pay(client: TestClient) -> Callable[..., dict[str, Any]]:
    def send(**overrides: Any) -> dict[str, Any]:
        response = client.post("/v1/transactions/score", json=make_payment(**overrides))
        assert response.status_code == 200, response.text
        return response.json()

    return send
