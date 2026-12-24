from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import redis
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app import metrics
from app.circuit_breaker import CircuitBreaker, CircuitOpenError, ModelTimeoutError
from app.feature_store import FeatureStore
from app.model import ModelArtifact
from app.models import TransactionRequest, TransactionResponse
from app.rules import RulesEngine

logger = logging.getLogger(__name__)

SCHEMA_LOCK_ID = 7_214_001

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        amount_minor INTEGER NOT NULL,
        currency TEXT NOT NULL,
        merchant_id TEXT NOT NULL,
        device_id TEXT NOT NULL,
        ip_country TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS idempotency_keys (
        key TEXT PRIMARY KEY,
        request_hash TEXT NOT NULL,
        decision_id TEXT,
        response_body JSONB,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS decisions (
        decision_id TEXT PRIMARY KEY,
        transaction_id TEXT NOT NULL,
        decision TEXT NOT NULL,
        score DOUBLE PRECISION,
        stage TEXT NOT NULL,
        rule_hits JSONB,
        features JSONB,
        model_version TEXT,
        latency_ms DOUBLE PRECISION NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS decisions_transaction_idx ON decisions (transaction_id)",
    """
    CREATE TABLE IF NOT EXISTS outbox_events (
        id BIGSERIAL PRIMARY KEY,
        event_type TEXT NOT NULL,
        payload JSONB NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        delivered_at TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS outbox_due_idx ON outbox_events (next_attempt_at) WHERE status = 'pending'",
]


class StoreConflictError(Exception):
    pass


def initialize_schema(pool: ConnectionPool) -> None:
    with pool.connection() as connection:
        # Several workers can start at once. The lock makes them take turns.
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (SCHEMA_LOCK_ID,))
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)


class PostgresStore:
    def __init__(
        self,
        pool: ConnectionPool,
        feature_store: FeatureStore | None = None,
        model: ModelArtifact | None = None,
        model_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._pool = pool
        self._feature_store = feature_store or FeatureStore()
        self._rules = RulesEngine()
        self._model = model
        self._model_breaker = model_breaker
        initialize_schema(pool)

    def check_ready(self) -> dict[str, bool]:
        checks = {}
        for name, check in (("postgres", self._ping_postgres), ("redis", self._feature_store.ping)):
            try:
                check()
                checks[name] = True
            except Exception:
                logger.warning("%s readiness check failed", name, exc_info=True)
                checks[name] = False
        return checks

    def _ping_postgres(self) -> None:
        with self._pool.connection(timeout=1) as connection:
            connection.execute("SELECT 1")

    def score_transaction(self, req: TransactionRequest) -> TransactionResponse:
        """Return exactly one decision per idempotency key.

        The key is claimed before any work happens. A concurrent duplicate waits
        on that row until the first request commits, then reads its answer. If
        the first request fails, the claim rolls back and the retry can proceed.
        """
        start = time.perf_counter()
        request_hash = _request_hash(req.model_dump())
        created_at = datetime.now(timezone.utc)

        with self._pool.connection() as connection:
            claimed = connection.execute(
                """
                INSERT INTO idempotency_keys (key, request_hash, created_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (key) DO NOTHING
                RETURNING key
                """,
                (req.idempotency_key, request_hash, created_at),
            ).fetchone()
            if claimed is None:
                return self._replay(connection, req.idempotency_key, request_hash)

            inserted = connection.execute(
                """
                INSERT INTO transactions (
                    transaction_id, user_id, amount_minor, currency,
                    merchant_id, device_id, ip_country, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (transaction_id) DO NOTHING
                RETURNING transaction_id
                """,
                (
                    req.transaction_id, req.user_id, req.amount_minor, req.currency,
                    req.merchant_id, req.device_id, req.ip_country, created_at,
                ),
            ).fetchone()
            if inserted is None:
                raise StoreConflictError("transaction_id was already scored under a different idempotency key")

            body = self._decide(req)
            body["decision_id"] = f"dec_{uuid.uuid4().hex}"
            body["latency_ms"] = (time.perf_counter() - start) * 1000

            connection.execute(
                "UPDATE idempotency_keys SET decision_id = %s, response_body = %s WHERE key = %s",
                (body["decision_id"], Jsonb(body), req.idempotency_key),
            )
            connection.execute(
                """
                INSERT INTO decisions (
                    decision_id, transaction_id, decision, score, stage,
                    rule_hits, features, model_version, latency_ms, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    body["decision_id"], req.transaction_id, body["decision"], body["score"], body["stage"],
                    Jsonb(body["reasons"]), Jsonb(body["features"]), body["model_version"],
                    body["latency_ms"], created_at,
                ),
            )
            if body["decision"] != "approve":
                # Same transaction as the decision, so an alert can't be lost.
                connection.execute(
                    "INSERT INTO outbox_events (event_type, payload) VALUES (%s, %s)",
                    (f"transaction.{body['decision']}", Jsonb({**body, "transaction_id": req.transaction_id})),
                )

        metrics.DECISIONS.labels(body["decision"], body["stage"]).inc()
        metrics.LATENCY.observe(time.perf_counter() - start)
        return TransactionResponse(**body)

    @staticmethod
    def _replay(connection: Any, key: str, request_hash: str) -> TransactionResponse:
        row = connection.execute(
            "SELECT request_hash, response_body FROM idempotency_keys WHERE key = %s", (key,)
        ).fetchone()
        if row is None or row[1] is None:
            raise StoreConflictError("idempotency key could not be resolved")
        if row[0] != request_hash:
            raise StoreConflictError("idempotency key reused with a different request")
        metrics.REPLAYS.inc()
        return TransactionResponse(**row[1])

    def _decide(self, req: TransactionRequest) -> dict[str, Any]:
        body: dict[str, Any] = {"score": None, "features": None, "model_factors": [], "model_version": None}
        try:
            features = self._feature_store.compute_features(
                user_id=req.user_id,
                transaction_id=req.transaction_id,
                amount_minor=req.amount_minor,
                merchant_id=req.merchant_id,
                device_id=req.device_id,
                ip_country=req.ip_country,
                timestamp=int(req.timestamp.timestamp()),
            )
        except redis.RedisError:
            # No history means no evidence of normal behaviour. Hard declines
            # still apply; everything else goes to a person.
            logger.exception("feature store unavailable")
            metrics.FALLBACKS.labels("redis").inc()
            rules = self._rules.evaluate(req.model_dump(), {})
            if rules["decision"] == "decline":
                return {**body, **rules}
            return {**body, "decision": "review", "reasons": ["feature_store_unavailable"], "stage": "degraded"}

        body["features"] = features
        rules = self._rules.evaluate(req.model_dump(), features)
        body.update(rules)
        if rules["stage"] != "model":
            return body

        if self._model is None or self._model_breaker is None:
            metrics.FALLBACKS.labels("model_missing").inc()
            return {**body, "stage": "rules_fallback"}
        try:
            score = self._model_breaker.call(self._model.predict_probability, features)
        except (CircuitOpenError, ModelTimeoutError) as exc:
            metrics.FALLBACKS.labels(type(exc).__name__).inc()
            return {**body, "stage": "rules_fallback"}
        except Exception:
            logger.exception("model failed")
            metrics.FALLBACKS.labels("model_error").inc()
            return {**body, "stage": "rules_fallback"}
        finally:
            metrics.BREAKER_OPEN.set(self._model_breaker.state == "open")

        return {
            **body,
            "decision": "review" if score >= self._model.threshold else "approve",
            "score": score,
            "model_factors": self._model.explain(features),
            "model_version": self._model.version,
        }


def _request_hash(payload: dict[str, Any]) -> str:
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
