from __future__ import annotations

from collections.abc import Iterator

import pytest
from psycopg_pool import ConnectionPool

from app.main import app
from app.worker import MAX_ATTEMPTS, backoff_seconds, process_batch


@pytest.fixture
def pool(client) -> Iterator[ConnectionPool]:
    with app.state.store._pool.connection() as connection:
        connection.execute("DELETE FROM outbox_events")
    yield app.state.store._pool


def status(pool: ConnectionPool) -> list[tuple]:
    with pool.connection() as connection:
        return connection.execute("SELECT status, attempts FROM outbox_events ORDER BY id").fetchall()


def make_due(pool: ConnectionPool, attempts: int | None = None) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE outbox_events SET next_attempt_at = NOW(), attempts = COALESCE(%s, attempts)", (attempts,)
        )


def fail(*_) -> None:
    raise ConnectionError("webhook down")


def test_only_alerts_are_queued_and_delivered_once(pool: ConnectionPool, pay) -> None:
    pay(amount_minor=500)
    declined = pay(amount_minor=200_000)
    sent = []
    process_batch(pool, lambda event_id, kind, payload: sent.append((kind, payload["decision_id"])))
    process_batch(pool, lambda *_: sent.append("again"))
    assert sent == [("transaction.decline", declined["decision_id"])]
    assert status(pool) == [("delivered", 1)]


def test_failed_delivery_is_retried_after_a_delay(pool: ConnectionPool, pay) -> None:
    pay(amount_minor=200_000)
    assert process_batch(pool, fail) == 1
    assert process_batch(pool, fail) == 0  # still backing off
    make_due(pool)
    process_batch(pool, lambda *_: None)
    assert status(pool) == [("delivered", 2)]


def test_event_is_parked_after_the_last_attempt(pool: ConnectionPool, pay) -> None:
    pay(amount_minor=200_000)
    make_due(pool, attempts=MAX_ATTEMPTS - 1)
    process_batch(pool, fail)
    assert status(pool) == [("dead", MAX_ATTEMPTS)]


def test_backoff_grows_and_is_capped() -> None:
    assert [backoff_seconds(n) for n in (1, 2, 3, 20)] == [2, 4, 8, 300]
