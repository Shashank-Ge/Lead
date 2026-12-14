"""Logical / probabilistic coherence checks.

Each check applies only where its assumptions hold, and the caller is responsible for
supplying valid relation instances:

* complement:   A and not-A are exhaustive and mutually exclusive. Violation |P(A)+P(¬A)-1|.
* entailment:   A => B holds in every world. Violation max(0, P(A) - P(B)).
* equivalence:  two questions with identical answer semantics. Violation = total
                variation distance between the aligned distributions.
* permutation:  the same request with permuted option order. Violation = TV distance
                after mapping back to option ids. Option *ids* move with their text.

A violation counts as "pass" when it is <= ``tol``. The tolerance is frozen at 0.05 in
configs/evaluation.yaml. Coherence is necessary, not sufficient: the uniform predictor is
perfectly permutation-equivariant and complement-coherent (cf. Feng 2026, JevBench,
where a uniform reference outranks all evaluated models on coherence).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_TOL = 0.05


def complement_violation(p_a: float, p_not_a: float) -> float:
    return abs(p_a + p_not_a - 1.0)


def entailment_violation(p_a: float, p_b: float) -> float:
    return max(0.0, p_a - p_b)


def tv_distance(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    if set(p) != set(q):
        raise ValueError("distributions over different supports")
    return 0.5 * sum(abs(p[k] - q[k]) for k in p)


def summarize(violations: Sequence[float], tol: float = DEFAULT_TOL) -> dict[str, Any]:
    v = np.asarray(violations, dtype=float)
    if v.size == 0:
        return {"n": 0, "pass_rate": None, "mean_violation": None, "max_violation": None}
    return {"n": int(v.size), "pass_rate": float(np.mean(v <= tol)),
            "mean_violation": float(v.mean()), "max_violation": float(v.max()), "tol": tol}


def permutation_consistency(pairs: Sequence[tuple[Mapping[str, float], Mapping[str, float]]],
                            tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """pairs of (prediction on original order, prediction on permuted order), keyed by option id."""
    tv = [tv_distance(a, b) for a, b in pairs]
    flips = [max(a, key=a.__getitem__) != max(b, key=b.__getitem__) for a, b in pairs]
    out = summarize(tv, tol)
    out["argmax_flip_rate"] = float(np.mean(flips)) if flips else None
    return out
