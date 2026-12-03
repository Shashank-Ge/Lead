"""Prediction schema and strict validation against a request.

A prediction is *valid* only if it is status ``ok`` and its probabilities are well formed
for the request's task type and option set. Invalid, timed-out and errored predictions
are kept, not dropped: the evaluator scores them under the documented invalid-response
policy (see ``apex.evaluation.runner``).
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from apex.schemas.decision import SIMPLEX_TOL, DecisionRequest, TaskType


class PredictionStatus(StrEnum):
    OK = "ok"
    INVALID = "invalid"
    TIMEOUT = "timeout"
    ERROR = "error"
    REFUSAL = "refusal"


class Telemetry(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    provider_request_id: str | None = None
    mocked: bool = False


class DecisionPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    model_id: str
    status: PredictionStatus = PredictionStatus.OK
    probabilities: dict[str, float] = Field(default_factory=dict)
    abstain: bool = False
    error: str | None = None
    telemetry: Telemetry = Field(default_factory=Telemetry)
    raw: dict[str, Any] | None = None


class PredictionValidationError(ValueError):
    pass


def validate_prediction(pred: DecisionPrediction, req: DecisionRequest) -> None:
    """Raise ``PredictionValidationError`` if ``pred`` is not a well-formed answer to ``req``."""
    if pred.request_id != req.request_id:
        raise PredictionValidationError("request_id mismatch")
    if pred.status is not PredictionStatus.OK:
        raise PredictionValidationError(f"status={pred.status}")
    ids = set(req.input.option_ids)
    if set(pred.probabilities) != ids:
        raise PredictionValidationError(
            f"probability keys {sorted(pred.probabilities)} != options {sorted(ids)}"
        )
    for k, v in pred.probabilities.items():
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise PredictionValidationError(f"invalid probability {v!r} for {k}")
    if req.input.task_type is not TaskType.MULTILABEL:
        total = math.fsum(pred.probabilities.values())
        if abs(total - 1.0) > SIMPLEX_TOL:
            raise PredictionValidationError(f"probabilities sum to {total}")
