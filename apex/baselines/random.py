"""B0: uniform predictor. Validates scoring and gives the chance reference.

For K options: accuracy is 1/K in expectation (with argmax ties to index 0 it is exactly
the rate at which gold sits at position 0), NLL = log K, Brier = 1 - 1/K. These closed
forms are asserted in tests/evaluation.
"""

from __future__ import annotations

from apex.baselines.base import Capabilities, ok
from apex.schemas.decision import DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction


class UniformBaseline:
    model_id = "b0-uniform"

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.BINARY, TaskType.CATEGORICAL,
                                                  TaskType.ORDINAL}))

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        ids = request.input.option_ids
        return ok(request, self.model_id, {i: 1.0 / len(ids) for i in ids})
