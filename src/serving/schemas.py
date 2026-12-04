"""Pydantic request/response schemas for the online scoring API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import config as C

_Money = Field(default=None, ge=0, le=C.MAX_AMOUNT, allow_inf_nan=False)


class TransactionRequest(BaseModel):
    """One transaction. Optional balance fields may be null/missing (imputed + flagged)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: str = Field(min_length=1, max_length=64)
    step: int = Field(ge=1, le=10_000_000, description="hour index since start of observation")
    type: str = Field(min_length=1, max_length=32)
    amount: float = Field(ge=0, le=C.MAX_AMOUNT, allow_inf_nan=False)
    oldbalance_org: Optional[float] = _Money
    newbalance_orig: Optional[float] = _Money
    oldbalance_dest: Optional[float] = _Money
    newbalance_dest: Optional[float] = _Money
    dest_is_merchant: Optional[bool] = None

    @field_validator("type")
    @classmethod
    def _normalise_type(cls, v: str) -> str:
        return v.upper()


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: str            # allow | review | block
    scoring_mode: str        # model | fallback
    model_version: str
    warnings: list[str] = []
    latency_ms: float
