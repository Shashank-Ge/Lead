"""B1: majority / prior baseline.

APEX-T option ids are shuffled, so a per-id majority class is degenerate (≈1/K). The
meaningful prior is over *answer type*: the train-split rate pi of "cannot be
determined" answers. The prediction puts pi on the undetermined option and spreads
(1 - pi) uniformly over the value options. The undetermined option is identified by its
fixed, model-visible text, which every request contains.

For datasets with fixed label sets (e.g. a binary public benchmark), it predicts the
train-split label frequency over option ids.

Frequencies are estimated from the train split only (guarded).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from apex.baselines.base import Capabilities, guard_fit_data, ok
from apex.data.renderers import UNDETERMINED_TEXT
from apex.schemas.decision import DecisionExample, DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction


class PriorBaseline:
    model_id = "b1-prior"

    def __init__(self, smoothing: float = 1.0) -> None:
        self.smoothing = smoothing
        self.p_undetermined: float | None = None
        self.id_freq: dict[str, float] = {}

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL, TaskType.BINARY}),
                            requires_training=True)

    def fit(self, train: Sequence[DecisionExample],
            calibration: Sequence[DecisionExample] = ()) -> None:
        guard_fit_data(train, calibration)
        if not train:
            raise ValueError("empty train set")
        und = sum(not ex.target.answerable for ex in train)
        self.p_undetermined = (und + self.smoothing) / (len(train) + 2 * self.smoothing)
        c = Counter(i for ex in train for i in ex.target.correct_option_ids)
        tot = sum(c.values())
        self.id_freq = {k: v / tot for k, v in c.items()}

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        if self.p_undetermined is None:
            raise RuntimeError("not fitted")
        opts = request.input.options
        und = [o.id for o in opts if o.text == UNDETERMINED_TEXT]
        if len(und) == 1:
            k = len(opts) - 1
            probs = {o.id: (self.p_undetermined if o.id == und[0]
                            else (1 - self.p_undetermined) / k) for o in opts}
        else:
            raw = {o.id: self.id_freq.get(o.id, 0.0) + 1e-3 for o in opts}
            z = sum(raw.values())
            probs = {k: v / z for k, v in raw.items()}
        return ok(request, self.model_id, probs)
