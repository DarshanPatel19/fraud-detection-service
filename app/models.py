from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

from pydantic import AwareDatetime, BaseModel, Field, field_validator

Identifier = Annotated[str, Field(min_length=1, max_length=128)]
MAX_CLOCK_SKEW = timedelta(minutes=5)


class TransactionRequest(BaseModel):
    transaction_id: Identifier
    idempotency_key: Identifier
    user_id: Identifier
    amount_minor: int = Field(gt=0, le=1_000_000_000)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    merchant_id: Identifier
    merchant_category: Identifier
    device_id: Identifier
    ip_country: str = Field(pattern=r"^[A-Z]{2}$")
    timestamp: AwareDatetime

    @field_validator("timestamp")
    @classmethod
    def not_in_the_future(cls, value: datetime) -> datetime:
        if value > datetime.now(timezone.utc) + MAX_CLOCK_SKEW:
            raise ValueError("timestamp is in the future")
        return value


class TransactionResponse(BaseModel):
    decision_id: str
    decision: str
    score: float | None
    reasons: list[str]
    stage: str
    latency_ms: float
    features: dict[str, Any] | None = None
    model_factors: list[dict[str, Any]] = []
    model_version: str | None = None
