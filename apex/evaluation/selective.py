"""Selective prediction: risk-coverage analysis.

Convention: the score is max-probability confidence unless the system supplies its own
abstention score. Examples are sorted by descending score, with ties broken
deterministically by index (stable sort). Invalid predictions keep confidence 0 and
count as errors, so they are rejected first but never vanish from the denominator of
coverage. An explicit ``abstain`` flag is scored by the policy in ``runner.py``. Full-
coverage results are always reported separately from selective results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArr = NDArray[np.float64]


def risk_coverage(score: FloatArr, correct: NDArray[np.bool_]) -> tuple[FloatArr, FloatArr]:
    n = len(score)
    if n == 0:
        raise ValueError("empty")
    order = np.argsort(-score, kind="stable")
    errs = (~correct[order]).astype(float)
    k = np.arange(1, n + 1)
    return k / n, np.cumsum(errs) / k


def aurc(score: FloatArr, correct: NDArray[np.bool_]) -> float:
    """Area under the risk-coverage curve: mean selective risk over coverages k/n."""
    _, risk = risk_coverage(score, correct)
    return float(risk.mean())


def oracle_aurc(correct: NDArray[np.bool_]) -> float:
    return aurc(correct.astype(float), correct)


def accuracy_at_coverage(score: FloatArr, correct: NDArray[np.bool_], c: float) -> float:
    cov, risk = risk_coverage(score, correct)
    i = int(np.ceil(c * len(cov))) - 1
    return float(1.0 - risk[max(i, 0)])


def coverage_at_risk(score: FloatArr, correct: NDArray[np.bool_], r: float) -> float:
    cov, risk = risk_coverage(score, correct)
    ok = np.flatnonzero(risk <= r + 1e-12)
    return float(cov[ok.max()]) if ok.size else 0.0


def selective_report(score: FloatArr, correct: NDArray[np.bool_],
                     high_conf: float = 0.9) -> dict[str, Any]:
    a = aurc(score, correct)
    o = oracle_aurc(correct)
    return {
        "aurc": a,
        "oracle_aurc": o,
        "excess_aurc": a - o,
        "acc_at_coverage": {str(c): accuracy_at_coverage(score, correct, c)
                            for c in (0.5, 0.8, 0.9)},
        "coverage_at_risk": {str(r): coverage_at_risk(score, correct, r)
                             for r in (0.01, 0.05, 0.1)},
        "high_confidence_error_rate": float(np.mean((score >= high_conf) & ~correct)),
        "high_confidence_threshold": high_conf,
    }
