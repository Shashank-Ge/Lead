"""Model-independent evaluation runner.

Invalid-response policy (frozen, protocol v0.1):
* Every request yields exactly one prediction record. Nothing is dropped.
* A prediction that fails ``validate_prediction`` (or has status invalid, timeout, error
  or refusal) is scored as **incorrect** and contributes the **uniform** distribution to
  NLL/Brier/ECE. Its selective-prediction score is 0, so it is rejected first.
* No retries happen at the runner level. Adapters own their documented retry policies.
* Counts of every status are reported.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from apex.baselines.base import DecisionModelAdapter
from apex.evaluation import calibration, metrics, selective
from apex.evaluation.profiling import efficiency_report
from apex.schemas.decision import DecisionExample, Split
from apex.schemas.prediction import (
    DecisionPrediction,
    PredictionStatus,
    PredictionValidationError,
    validate_prediction,
)

FORBIDDEN_EVAL_SPLITS_DEFAULT = {Split.TEST, Split.OOD_TEST}


class SealedSplitError(RuntimeError):
    pass


def run_predictions(adapter: DecisionModelAdapter, examples: Sequence[DecisionExample],
                    allow_sealed: bool = False) -> tuple[list[DecisionPrediction], float]:
    if not allow_sealed:
        bad = {ex.metadata.split for ex in examples} & FORBIDDEN_EVAL_SPLITS_DEFAULT
        if bad:
            raise SealedSplitError(f"refusing to evaluate on sealed splits {bad} "
                                   "without allow_sealed=True (confirmatory runs only)")
    preds = []
    t0 = time.perf_counter()
    for ex in examples:
        req = ex.to_request()
        s = time.perf_counter()
        try:
            p = adapter.predict(req)
        except Exception as e:  # adapter crash -> recorded as ERROR, never dropped
            p = DecisionPrediction(request_id=req.request_id, model_id=adapter.model_id,
                                   status=PredictionStatus.ERROR, error=type(e).__name__)
        if p.telemetry.latency_ms is None:
            p = p.model_copy(update={"telemetry": p.telemetry.model_copy(
                update={"latency_ms": 1000 * (time.perf_counter() - s)})})
        preds.append(p)
    return preds, time.perf_counter() - t0


def score(examples: Sequence[DecisionExample], preds: Sequence[DecisionPrediction],
          *, measurement: str = "local_end_to_end", wall_seconds: float = 0.0) -> dict[str, Any]:
    if len(examples) != len(preds):
        raise ValueError("one prediction per example required")
    K = {len(ex.input.options) for ex in examples}
    if len(K) != 1:
        raise ValueError("scoring requires a fixed option count per evaluation set")
    k = K.pop()
    n = len(examples)
    P = np.full((n, k), 1.0 / k)
    y = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    statuses: dict[str, int] = defaultdict(int)
    for i, (ex, p) in enumerate(zip(examples, preds, strict=True)):
        ids = list(ex.input.option_ids)
        y[i] = ids.index(ex.target.correct_option_ids[0])
        try:
            validate_prediction(p, ex.to_request())
            P[i] = [p.probabilities[o] for o in ids]
            P[i] /= P[i].sum()  # remove <=1e-6 float drift only (validated above)
            valid[i] = True
            statuses["ok"] += 1
        except PredictionValidationError:
            statuses[p.status.value if p.status is not PredictionStatus.OK else "invalid"] += 1
    correct = metrics.per_example_correct(P, y, valid)
    conf = np.where(valid, P.max(axis=1), 0.0)
    cls = metrics.classification_report(np.where(valid, P.argmax(axis=1), -1).clip(0), y, k)

    def subset(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {"n": int(mask.sum()), "accuracy": float(correct[mask].mean()),
                "nll": float(metrics.per_example_nll(P[mask], y[mask]).mean()),
                "brier": float(metrics.per_example_brier(P[mask], y[mask]).mean())}

    fam = np.array([ex.metadata.scenario_family for ex in examples])
    depth = np.array([int(ex.metadata.difficulty.get("event_depth", -1)) for ex in examples])
    answerable = np.array([ex.target.answerable for ex in examples])
    lat = [p.telemetry.latency_ms or 0.0 for p in preds]
    costs = [p.telemetry.cost_usd for p in preds if p.telemetry.cost_usd is not None]
    return {
        "n": n,
        "k_options": k,
        "statuses": dict(statuses),
        "invalid_rate": float(1 - valid.mean()),
        "full_coverage": {
            "accuracy": float(correct.mean()),
            "nll": metrics.nll(P, y),
            "brier": metrics.brier(P, y),
            "balanced_accuracy_by_option_position": cls["balanced_accuracy"],
            "macro_f1_by_option_position": cls["macro_f1"],
            "answerable": subset(answerable),
            "unanswerable": subset(~answerable),
        },
        "calibration": calibration.calibration_report(P, y, valid),
        "selective": selective.selective_report(conf, correct),
        "by_family": {f: subset(fam == f) for f in sorted(set(fam))},
        "by_event_depth": {str(d): subset(depth == d) for d in sorted(set(depth))},
        "efficiency": efficiency_report(
            lat, wall_seconds, int(correct.sum()), n,
            n_failed=n - int(valid.sum()), n_timeout=statuses.get("timeout", 0),
            cost_usd=sum(costs) if costs else None, measurement=measurement),  # type: ignore[arg-type]
        "_per_example": {"correct": correct.tolist(),
                         "nll": metrics.per_example_nll(P, y).tolist(),
                         "brier": metrics.per_example_brier(P, y).tolist(),
                         "confidence": conf.tolist()},
    }


def write_predictions(preds: Sequence[DecisionPrediction], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(p.model_dump_json() + "\n")


def read_predictions(path: Path) -> list[DecisionPrediction]:
    with path.open(encoding="utf-8") as f:
        return [DecisionPrediction.model_validate_json(line) for line in f if line.strip()]


def strip_private(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if not k.startswith("_")}


def dump_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
