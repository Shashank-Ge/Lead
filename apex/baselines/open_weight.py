"""B3/B4: frozen open-weight decoder with direct option-letter logit scoring.

Method (following the System-One readout described by Geuter, Cheng & Alvarez-Melis,
2026, arXiv:2610.17205): render the request as a prompt with lettered options, run ONE
forward pass, and read the next-token logits of the single-token letters " A".." E" at
the final position. A softmax over those K logits gives the categorical distribution.

Known biases, measured in E004 and not assumed away:
* Letter/position bias. Mitigation under evaluation: average over cyclic permutations of
  the option order (cost x K). Off by default.
* Tokenization. Each letter must map to exactly one token, which is asserted at load
  time. Multi-token option *texts* are never scored by summed log-probabilities here.
* These logits are not calibrated probabilities. Calibration is evaluated (E010) and
  temperature-scaled on the calibration split only.

STATUS: implemented, NOT executed. torch/transformers are not installed (optional
``neural`` extra), and the machine has no GPU (BLK-1). Model choice is deferred to
ADR-004 pending verified licence/size checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from apex.baselines.base import BlockedError, Capabilities, ok
from apex.schemas.decision import DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction

LETTERS = "ABCDEFGHIJ"

PROMPT = (
    "{state}\n\nQuestion: {question}\n"
    "{options}\n"
    "Answer with the letter of the correct option.\nAnswer:"
)


def render_prompt(
    request: DecisionRequest, order: list[int] | None = None
) -> tuple[str, list[str]]:
    opts = list(request.input.options)
    order = order or list(range(len(opts)))
    lines = [f"{LETTERS[i]}. {opts[j].text}" for i, j in enumerate(order)]
    return (PROMPT.format(state=request.input.state, question=request.input.question,
                          options="\n".join(lines)), [opts[j].id for j in order])


@dataclass(frozen=True)
class OpenWeightConfig:
    model_name: str
    revision: str  # exact commit hash; required for reproducibility
    dtype: str = "bfloat16"
    device: str = "cuda"
    permutation_average: bool = False
    max_input_tokens: int = 8192


class OptionLogitAdapter:
    def __init__(self, cfg: OpenWeightConfig) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as e:
            raise BlockedError("install the 'neural' extra (torch, transformers)") from e
        self.cfg = cfg
        self.model_id = f"b4-option-logit:{cfg.model_name}@{cfg.revision[:12]}"
        self.tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=cfg.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, revision=cfg.revision, torch_dtype=getattr(torch, cfg.dtype)
        ).to(cfg.device).eval()
        self.letter_ids = []
        for L in LETTERS:
            ids = self.tok.encode(" " + L, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"letter {L!r} is not a single token: {ids}")
            self.letter_ids.append(ids[0])

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL, TaskType.BINARY}),
                            requires_gpu=True)

    def _letter_logprobs(self, prompt: str, k: int) -> list[float]:
        import torch

        enc = self.tok(prompt, return_tensors="pt", truncation=False).to(self.cfg.device)
        if enc["input_ids"].shape[1] > self.cfg.max_input_tokens:
            raise ValueError("input exceeds max_input_tokens")
        with torch.inference_mode():
            logits = self.model(**enc).logits[0, -1, self.letter_ids[:k]].float()
        out: list[float] = torch.log_softmax(logits, dim=-1).tolist()
        return out

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        import math

        k = len(request.input.options)
        orders = [list(range(k))]
        if self.cfg.permutation_average:
            orders = [[(i + s) % k for i in range(k)] for s in range(k)]
        acc: dict[str, float] = {o.id: 0.0 for o in request.input.options}
        for order in orders:
            prompt, ids = render_prompt(request, order)
            for oid, lp in zip(ids, self._letter_logprobs(prompt, k), strict=True):
                acc[oid] += math.exp(lp) / len(orders)
        return ok(request, self.model_id, acc)


def describe() -> dict[str, Any]:
    return {"status": "implemented_not_executed", "blocked_by": ["BLK-1 no GPU",
                                                                 "neural extra not installed"]}
