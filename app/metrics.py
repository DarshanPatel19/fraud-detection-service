from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

DECISIONS = Counter("fraud_decisions_total", "Decisions made", ["decision", "stage"])
REPLAYS = Counter("fraud_idempotent_replays_total", "Requests answered with a stored decision")
FALLBACKS = Counter("fraud_fallbacks_total", "Decisions made without a dependency", ["cause"])
LATENCY = Histogram(
    "fraud_decision_seconds",
    "Time to make and store a decision",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0),
)
BREAKER_OPEN = Gauge("fraud_model_breaker_open", "1 while the model circuit breaker is open")
