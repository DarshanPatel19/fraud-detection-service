from __future__ import annotations

import os
from typing import Any

import redis

from app.features import DAY, HOUR, build_features

HISTORY_TTL = 90 * DAY

# Reads the user's history, then records this transaction, in one atomic step.
# The raw reading is cached per transaction, so a retry returns the original
# values and never counts the same payment twice.
OBSERVE_LUA = """
local cached = redis.call('GET', KEYS[4])
if cached then return cjson.decode(cached) end

local txn, ts, amount = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3])
local hour, day, ttl = tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6])

redis.call('ZADD', KEYS[1], ts, txn)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ts - day)
local h = redis.call('HMGET', KEYS[2], 'count', 'sum', 'sum_sq')
local reading = {
  tostring(redis.call('ZCOUNT', KEYS[1], '(' .. (ts - hour), ts)),
  tostring(redis.call('ZCOUNT', KEYS[1], '(' .. (ts - day), ts)),
  h[1] or '0', h[2] or '0', h[3] or '0'
}
for i = 7, 10 do  -- user, merchant, device, country: when was each first seen?
  redis.call('HSETNX', KEYS[3], ARGV[i], ts)
  reading[#reading + 1] = redis.call('HGET', KEYS[3], ARGV[i])
end

redis.call('HINCRBYFLOAT', KEYS[2], 'count', 1)
redis.call('HINCRBYFLOAT', KEYS[2], 'sum', ARGV[3])
redis.call('HINCRBYFLOAT', KEYS[2], 'sum_sq', string.format('%.0f', amount * amount))
redis.call('EXPIRE', KEYS[1], day)
redis.call('EXPIRE', KEYS[2], ttl)
redis.call('EXPIRE', KEYS[3], ttl)
redis.call('SET', KEYS[4], cjson.encode(reading), 'EX', day)
return reading
"""


class FeatureStore:
    def __init__(self, client: redis.Redis | None = None) -> None:
        self._client = client or redis.Redis(
            host=os.environ.get("REDIS_HOST", "127.0.0.1"),
            port=int(os.environ.get("REDIS_PORT", "6379")),
            db=int(os.environ.get("REDIS_DB", "0")),
            socket_connect_timeout=0.25,
            socket_timeout=0.25,
        )
        self._observe = self._client.register_script(OBSERVE_LUA)

    def ping(self) -> bool:
        return bool(self._client.ping())

    def compute_features(
        self,
        *,
        user_id: str,
        transaction_id: str,
        amount_minor: int,
        merchant_id: str,
        device_id: str,
        ip_country: str,
        timestamp: int,
    ) -> dict[str, Any]:
        prefix = f"user:{{{user_id}}}"
        reading = self._observe(
            keys=[f"{prefix}:times", f"{prefix}:spend", f"{prefix}:first_seen", f"{prefix}:txn:{transaction_id}"],
            args=[
                transaction_id, timestamp, amount_minor, HOUR, DAY, HISTORY_TTL,
                "user", f"merchant:{merchant_id}", f"device:{device_id}", f"country:{ip_country}",
            ],
        )
        v1h, v24h, count, total, total_sq, user, merchant, device, country = (float(value) for value in reading)
        return build_features(
            amount=amount_minor,
            now=timestamp,
            v1h=int(v1h),
            v24h=int(v24h),
            count=count,
            total=total,
            total_sq=total_sq,
            user_since=int(user),
            merchant_since=int(merchant),
            device_since=int(device),
            country_since=int(country),
        )
