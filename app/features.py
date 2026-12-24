"""Point-in-time feature definitions shared by training and serving.

`OfflineHistory` is the pure-Python twin of the Lua script in `feature_store.py`.
Training replays transactions through it, and `tests/test_feature_parity.py`
checks that both produce identical values, so the model never sees a feature
computed one way offline and another way online.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

FEATURE_ORDER = (
    "velocity_1h",
    "velocity_24h",
    "amount_zscore",
    "user_new",
    "merchant_new",
    "device_new",
    "country_new",
)

HOUR = 3600
DAY = 24 * HOUR
TRUST_AFTER = DAY
MIN_HISTORY = 5
ZSCORE_LIMIT = 10.0


def amount_zscore(amount: int, count: float, total: float, total_sq: float) -> float:
    """Deviation of `amount` from the user's *earlier* spending.

    The current amount is excluded: including it caps the score at
    (n - 1) / sqrt(n), which hides large outliers for users with short histories.
    """
    if count < MIN_HISTORY:
        return 0.0
    mean = total / count
    stddev = math.sqrt(max(total_sq / count - mean * mean, 0.0))
    # A user who always spends the same amount has no spread; use 10% of the mean.
    stddev = max(stddev, 0.1 * mean, 1.0)
    zscore = (amount - mean) / stddev
    return round(max(-ZSCORE_LIMIT, min(ZSCORE_LIMIT, zscore)), 6)


def is_new(first_seen: int, now: int) -> bool:
    """Something is new until it is a day old.

    Trusting it straight away would let a thief's own first charge make their
    device look familiar for every charge after it.
    """
    return first_seen > now - TRUST_AFTER


def build_features(
    *, amount: int, now: int, v1h: int, v24h: int, count: float, total: float, total_sq: float,
    user_since: int, merchant_since: int, device_since: int, country_since: int,
) -> dict[str, Any]:
    return {
        "velocity_1h": v1h,
        "velocity_24h": v24h,
        "amount_zscore": amount_zscore(amount, count, total, total_sq),
        "user_new": is_new(user_since, now),
        "merchant_new": is_new(merchant_since, now),
        "device_new": is_new(device_since, now),
        "country_new": is_new(country_since, now),
    }


@dataclass
class OfflineHistory:
    """One user's history, updated one transaction at a time."""

    times: deque[int] = field(default_factory=deque)
    count: float = 0.0
    total: float = 0.0
    total_sq: float = 0.0
    first_seen: dict[tuple[str, str], int] = field(default_factory=dict)

    def observe(self, *, amount: int, merchant: str, device: str, country: str, timestamp: int) -> dict[str, Any]:
        self.times.append(timestamp)
        while self.times[0] <= timestamp - DAY:
            self.times.popleft()
        features = build_features(
            amount=amount,
            now=timestamp,
            v1h=sum(1 for t in self.times if t > timestamp - HOUR),
            v24h=len(self.times),
            count=self.count,
            total=self.total,
            total_sq=self.total_sq,
            user_since=self.first_seen.setdefault(("user", ""), timestamp),
            merchant_since=self.first_seen.setdefault(("merchant", merchant), timestamp),
            device_since=self.first_seen.setdefault(("device", device), timestamp),
            country_since=self.first_seen.setdefault(("country", country), timestamp),
        )
        self.count += 1
        self.total += amount
        self.total_sq += amount * amount
        return features
