from __future__ import annotations

import random

import redis

from app.feature_store import FeatureStore
from app.features import DAY, HOUR, OfflineHistory, amount_zscore


def test_offline_and_online_features_match(redis_client: redis.Redis) -> None:
    """Guards against training-serving skew."""
    rng = random.Random(7)
    online, offline = FeatureStore(redis_client), OfflineHistory()
    clock = 1_750_000_000
    for i in range(400):
        clock += rng.choice([1, 60, HOUR - 1, HOUR, 5 * HOUR, DAY - 1, DAY, 2 * DAY])
        amount, merchant = rng.randint(1, 99_999), f"m_{rng.randint(0, 9)}"
        device, country = f"d_{rng.randint(0, 3)}", rng.choice(["US", "CA", "GB"])
        expected = offline.observe(amount=amount, merchant=merchant, device=device, country=country, timestamp=clock)
        actual = online.compute_features(
            user_id="u", transaction_id=f"t{i}", amount_minor=amount, merchant_id=merchant,
            device_id=device, ip_country=country, timestamp=clock,
        )
        assert actual == expected, f"transaction {i}"


def observe(history: OfflineHistory, at: int, **overrides) -> dict:
    fields = {"amount": 1000, "merchant": "m", "device": "d", "country": "US", **overrides}
    return history.observe(timestamp=at, **fields)


def test_velocity_windows_are_separate() -> None:
    history = OfflineHistory()
    observe(history, DAY)
    later = observe(history, DAY + 11 * HOUR)
    assert (later["velocity_1h"], later["velocity_24h"]) == (1, 2)


def test_a_device_is_not_trusted_until_it_is_a_day_old() -> None:
    history = OfflineHistory()
    observe(history, DAY)
    assert observe(history, 5 * DAY, device="thief")["device_new"]
    assert observe(history, 5 * DAY + 60, device="thief")["device_new"]
    assert not observe(history, 6 * DAY, device="thief")["device_new"]


def test_zscore_ignores_the_current_amount() -> None:
    assert amount_zscore(100_000, 6, 6000, 6_000_000) == 10.0  # six payments of 1000, then 100x
    assert amount_zscore(100_000, 4, 4000, 4_000_000) == 0.0  # too little history to judge
