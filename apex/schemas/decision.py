"""Typed decision schema (v1.0.0).

Design invariant: model-visible fields live only in ``DecisionInput``. Everything an
inference adapter may receive is produced by ``DecisionExample.to_request()``, which
returns a ``DecisionRequest`` holding an opaque request id and the input, and nothing
else. Targets, state traces, seeds, scenario family and difficulty metadata are
evaluation-only.

Probability semantics per task type:

* ``binary`` / ``categorical`` / ``ordinal``: the target distribution is a point in the
  simplex over option ids (sums to 1).
* ``multilabel``: the target holds independent per-option marginals in [0, 1]. They
  are *not* normalized.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from apex.utils.hashing import sha256_text

SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
SIMPLEX_TOL = 1e-6


class TaskType(StrEnum):
    BINARY = "binary"
    CATEGORICAL = "categorical"
    MULTILABEL = "multilabel"
    ORDINAL = "ordinal"


class Split(StrEnum):
    TRAIN = "train"
    DEVELOPMENT = "development"
    CALIBRATION = "calibration"
    TEST = "test"
    OOD_TEST = "ood_test"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Option(_Strict):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    text: str = Field(min_length=1)


class EvidenceDocument(_Strict):
    id: str = Field(min_length=1)
    text: str


class DecisionInput(_Strict):
    """Model-visible input. Nothing in here may be derived from the answer."""

    task_type: TaskType
    state: str
    question: str = Field(min_length=1)
    options: tuple[Option, ...] = Field(min_length=2)
    documents: tuple[EvidenceDocument, ...] = ()
    language: str = "en"

    @model_validator(mode="after")
    def _unique_option_ids(self) -> Self:
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate option ids: {ids}")
        if self.task_type is TaskType.BINARY and len(ids) != 2:
            raise ValueError("binary tasks require exactly two options")
        return self

    @property
    def option_ids(self) -> tuple[str, ...]:
        return tuple(o.id for o in self.options)


class Target(_Strict):
    """Ground truth. Evaluation-only."""

    task_type: TaskType
    correct_option_ids: tuple[str, ...] = Field(min_length=1)
    distribution: dict[str, float]
    answerable: bool = True
    label_source: Literal["deterministic_execution", "human_annotation", "dataset_label"]

    @model_validator(mode="after")
    def _check_distribution(self) -> Self:
        for k, v in self.distribution.items():
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"invalid probability {v} for option {k}")
        if self.task_type is TaskType.MULTILABEL:
            return self
        total = math.fsum(self.distribution.values())
        if abs(total - 1.0) > SIMPLEX_TOL:
            raise ValueError(f"categorical target distribution sums to {total}, not 1")
        if len(self.correct_option_ids) != 1 and self.task_type is not TaskType.CATEGORICAL:
            raise ValueError("binary/ordinal targets must have exactly one correct option")
        return self


class Provenance(_Strict):
    source: str
    license: str
    generator_version: str | None = None
    generation_seed: int | None = None
    upstream_revision: str | None = None


class ExampleMetadata(BaseModel):
    """Evaluation-only metadata (never passed to models)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: Split
    scenario_family: str
    template_id: str
    program_hash: str
    structure_hash: str
    provenance: Provenance
    difficulty: dict[str, int | float] = Field(default_factory=dict)
    annotation: dict[str, Any] | None = None
    contamination: dict[str, Any] | None = None
    state_trace: list[dict[str, Any]] | None = None


class DecisionRequest(_Strict):
    """Exactly what an adapter receives."""

    request_id: str
    input: DecisionInput


class DecisionExample(_Strict):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    example_id: str = Field(min_length=1)
    input: DecisionInput
    target: Target
    metadata: ExampleMetadata

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.input.task_type is not self.target.task_type:
            raise ValueError("input/target task_type mismatch")
        ids = set(self.input.option_ids)
        if not set(self.target.correct_option_ids) <= ids:
            raise ValueError("correct_option_ids not a subset of option ids")
        if set(self.target.distribution) != ids:
            raise ValueError("target distribution keys must equal option ids")
        return self

    @property
    def request_id(self) -> str:
        """Opaque id. It does not reveal split, family or index."""
        return sha256_text(self.example_id)[:20]

    def to_request(self) -> DecisionRequest:
        return DecisionRequest(request_id=self.request_id, input=self.input)
