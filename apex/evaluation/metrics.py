"""Predictive and probabilistic metrics.

Conventions (frozen in research/benchmark-protocol.md, section "Metric conventions"):

* ``P`` is an (n, K) row-stochastic matrix aligned to each request's option order. ``y``
  holds gold option indices.
* Natural log. NLL clips p_y at ``EPS = 1e-12`` *only* inside the log, and the clipping
  count is reported.
* Multiclass Brier = sum_k (p_k - 1[k=y])^2 per example, averaged. Range [0, 2]
  (unnormalized; Brier 1950 form). Binary Brier = (p_1 - y)^2, range [0, 1].
* Argmax ties are broken toward the lowest index (numpy argmax) and documented as such.
* Invalid predictions are handled upstream (runner): they score as incorrect and
  contribute the uniform distribution to the probabilistic metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

EPS = 1e-12
FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]


def _check(P: FloatArr, y: IntArr) -> None:
    if P.ndim != 2 or y.ndim != 1 or P.shape[0] != y.shape[0]:
        raise ValueError(f"shape mismatch P{P.shape} y{y.shape}")
    if not np.all(np.isfinite(P)):
        raise ValueError("non-finite probabilities")
    if np.any(P < 0) or np.any(np.abs(P.sum(axis=1) - 1.0) > 1e-6):
        raise ValueError("P must be row-stochastic")
    if np.any(y < 0) or np.any(y >= P.shape[1]):
        raise ValueError("label index out of range")


def accuracy(P: FloatArr, y: IntArr, valid: NDArray[np.bool_] | None = None) -> float:
    _check(P, y)
    correct = P.argmax(axis=1) == y
    if valid is not None:
        correct &= valid
    return float(correct.mean())


def per_example_correct(P: FloatArr, y: IntArr,
                        valid: NDArray[np.bool_] | None = None) -> NDArray[np.bool_]:
    c = np.asarray(P.argmax(axis=1) == y, dtype=bool)
    return np.asarray(c & valid, dtype=bool) if valid is not None else c


def per_example_nll(P: FloatArr, y: IntArr) -> FloatArr:
    _check(P, y)
    py = P[np.arange(len(y)), y]
    return -np.log(np.maximum(py, EPS))


def nll(P: FloatArr, y: IntArr) -> dict[str, float]:
    v = per_example_nll(P, y)
    clipped = int(np.sum(P[np.arange(len(y)), y] < EPS))
    return {"nll": float(v.mean()), "clipped": clipped}


def per_example_brier(P: FloatArr, y: IntArr) -> FloatArr:
    _check(P, y)
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return np.asarray(((P - Y) ** 2).sum(axis=1), dtype=np.float64)


def brier(P: FloatArr, y: IntArr) -> float:
    return float(per_example_brier(P, y).mean())


def binary_brier(p1: FloatArr, y: IntArr) -> float:
    return float(np.mean((p1 - y) ** 2))


def confusion(pred: IntArr, y: IntArr, K: int) -> IntArr:
    M = np.zeros((K, K), dtype=np.int64)
    np.add.at(M, (y, pred), 1)
    return M


def classification_report(pred: IntArr, y: IntArr, K: int) -> dict[str, Any]:
    """Per-class precision/recall/F1, macro/micro F1, balanced accuracy.

    Classes absent from gold *and* predictions are excluded from macro averages. A class
    with zero predicted support has precision 0 (sklearn ``zero_division=0`` convention).
    """
    M = confusion(pred, y, K)
    tp = np.diag(M).astype(float)
    support = M.sum(axis=1).astype(float)
    predicted = M.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = (support > 0) | (predicted > 0)
    in_gold = support > 0
    return {
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "micro_f1": float(tp.sum() / max(1.0, support.sum())),
        "balanced_accuracy": float(rec[in_gold].mean()) if in_gold.any() else 0.0,
    }


def ordinal_mae(P: FloatArr, y: IntArr) -> dict[str, float]:
    """MAE of the argmax level and of the expected level (levels = column index)."""
    _check(P, y)
    levels = np.arange(P.shape[1])
    return {"mae_argmax": float(np.mean(np.abs(P.argmax(axis=1) - y))),
            "mae_expected": float(np.mean(np.abs(P @ levels - y)))}


def multilabel_metrics(
    Q: FloatArr, Y: NDArray[np.int_], threshold: float = 0.5
) -> dict[str, float]:
    """Independent per-label marginals Q (n, L) in [0, 1]. These are NOT row-normalized."""
    if Q.shape != Y.shape:
        raise ValueError("shape mismatch")
    if np.any((Q < 0) | (Q > 1)):
        raise ValueError("marginals must be in [0,1]")
    pred = threshold <= Q
    Yb = Y.astype(bool)
    tp = (pred & Yb).sum()
    fp = (pred & ~Yb).sum()
    fn = (~pred & Yb).sum()
    q = np.clip(Q, EPS, 1 - EPS)
    return {
        "subset_accuracy": float(np.all(pred == Yb, axis=1).mean()),
        "hamming_loss": float((pred != Yb).mean()),
        "micro_f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "mean_label_brier": float(((Q - Y) ** 2).mean()),
        "mean_label_nll": float(-(Y * np.log(q) + (1 - Y) * np.log(1 - q)).mean()),
    }
