"""Delivers review and decline alerts from the outbox to a webhook.

Delivery is at-least-once: a crash after sending but before recording success
sends the alert again, so receivers should de-duplicate on `X-Event-Id`.

Run with: python -m app.worker
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any

import httpx
from psycopg_pool import ConnectionPool

from app.store import initialize_schema

logger = logging.getLogger("outbox")

MAX_ATTEMPTS = 8
LEASE_SECONDS = 30
Deliver = Callable[[int, str, dict[str, Any]], None]


def backoff_seconds(attempts: int) -> int:
    return min(2**attempts, 300)


def process_batch(pool: ConnectionPool, deliver: Deliver, limit: int = 20) -> int:
    # Leasing pushes next_attempt_at forward and commits before sending. Other
    # workers skip these rows, and a crashed worker's rows come due again.
    with pool.connection() as connection:
        events = connection.execute(
            """
            UPDATE outbox_events
            SET attempts = attempts + 1, next_attempt_at = NOW() + make_interval(secs => %s)
            WHERE id IN (
                SELECT id FROM outbox_events
                WHERE status = 'pending' AND next_attempt_at <= NOW()
                ORDER BY id LIMIT %s
                FOR UPDATE SKIP LOCKED
            )
            RETURNING id, event_type, payload, attempts
            """,
            (LEASE_SECONDS, limit),
        ).fetchall()

    for event_id, event_type, payload, attempts in events:
        try:
            deliver(event_id, event_type, payload)
        except Exception as exc:
            status = "dead" if attempts >= MAX_ATTEMPTS else "pending"
            logger.warning("event %s attempt %s failed (%s): %s", event_id, attempts, status, exc)
            with pool.connection() as connection:
                connection.execute(
                    """
                    UPDATE outbox_events
                    SET status = %s, last_error = %s, next_attempt_at = NOW() + make_interval(secs => %s)
                    WHERE id = %s
                    """,
                    (status, str(exc)[:500], backoff_seconds(attempts), event_id),
                )
        else:
            with pool.connection() as connection:
                connection.execute(
                    "UPDATE outbox_events SET status = 'delivered', delivered_at = NOW() WHERE id = %s", (event_id,)
                )
    return len(events)


def webhook(url: str) -> Deliver:
    client = httpx.Client(timeout=1.0)

    def deliver(event_id: int, event_type: str, payload: dict[str, Any]) -> None:
        response = client.post(url, json={"type": event_type, "data": payload}, headers={"X-Event-Id": str(event_id)})
        response.raise_for_status()

    return deliver


def log_only(event_id: int, event_type: str, payload: dict[str, Any]) -> None:
    logger.info("event %s %s %s", event_id, event_type, payload["transaction_id"])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    url = os.environ.get("ALERT_WEBHOOK_URL")
    deliver = webhook(url) if url else log_only
    with ConnectionPool(conninfo=os.environ["DATABASE_URL"], min_size=1, max_size=2, open=True) as pool:
        initialize_schema(pool)
        while True:
            if process_batch(pool, deliver) == 0:
                time.sleep(1)


if __name__ == "__main__":
    main()
