"""Common model-adapter interface.

Adapters receive ``DecisionRequest`` objects only. A *fit* step, where present,
receives training examples and is restricted to the ``train`` split, plus
``calibration`` for post-hoc calibrators. The runner enforces this restriction.
Adapters must not alter benchmark semantics: they return a distribution over exactly
the request's option ids.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from apex.schemas.decision import DecisionExample, DecisionRequest, Split, TaskType
from apex.schemas.prediction import DecisionPrediction, Telemetry


class BlockedError(RuntimeError):
    """The adapter cannot run in this environment (missing credentials, GPU, approval)."""


class LeakageError(RuntimeError):
    pass


@dataclass(frozen=True)
class Capabilities:
    task_types: frozenset[TaskType]
    batch: bool = False
    requires_training: bool = False
    privileged_inputs: bool = False  # True if it reads beyond the model-visible request
    paid: bool = False
    requires_gpu: bool = False
    notes: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class DecisionModelAdapter(Protocol):
    model_id: str

    def capabilities(self) -> Capabilities: ...

    def predict(self, request: DecisionRequest) -> DecisionPrediction: ...


class TrainableAdapter(DecisionModelAdapter, Protocol):
    def fit(self, train: Sequence[DecisionExample],
            calibration: Sequence[DecisionExample] = ()) -> None: ...


ALLOWED_FIT_SPLITS = {Split.TRAIN}
ALLOWED_CALIBRATION_SPLITS = {Split.CALIBRATION}


def guard_fit_data(train: Sequence[DecisionExample],
                   calibration: Sequence[DecisionExample] = ()) -> None:
    for ex in train:
        if ex.metadata.split not in ALLOWED_FIT_SPLITS:
            raise LeakageError(f"{ex.example_id}: split {ex.metadata.split} used for fitting")
    for ex in calibration:
        if ex.metadata.split not in ALLOWED_CALIBRATION_SPLITS:
            raise LeakageError(f"{ex.example_id}: split {ex.metadata.split} used for calibration")


def predict_batch(adapter: DecisionModelAdapter,
                  requests: Sequence[DecisionRequest]) -> list[DecisionPrediction]:
    out = []
    for r in requests:
        t0 = time.perf_counter()
        p = adapter.predict(r)
        if p.telemetry.latency_ms is None:
            tel = p.telemetry.model_copy(update={"latency_ms": 1000 * (time.perf_counter() - t0)})
            p = p.model_copy(update={"telemetry": tel})
        out.append(p)
    return out


def ok(request: DecisionRequest, model_id: str, probs: dict[str, float],
       **telemetry: object) -> DecisionPrediction:
    return DecisionPrediction(request_id=request.request_id, model_id=model_id,
                              probabilities=probs, telemetry=Telemetry(**telemetry))
