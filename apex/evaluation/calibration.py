"""Calibration diagnostics and post-hoc calibrators.

ECE conventions (frozen):

* Top-label ECE uses ``n_bins = 15`` equal-width bins on [0, 1]. Bins are
  right-closed, except the first, which also includes 0. ECE = sum_b (|B_b| / n) |acc_b - conf_b|.
* Adaptive ECE uses equal-mass bins: quantiles of confidence, 15 bins.
* Classwise ECE: per-class equal-width ECE of p_k against 1[y=k], averaged over classes.

ECE is a *supplementary* diagnostic. It is biased, binning-dependent and not a proper
scoring rule (Kumar et al. 2019; Nixon et al. 2019). NLL and Brier are primary.

Temperature scaling (Guo et al. 2017) is fit by minimizing NLL on the *calibration
split only* over log T in [log 0.05, log 20] with bounded scalar optimization.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]
N_BINS = 15


def _bin_index(conf: FloatArr, n_bins: int) -> IntArr:
    # right-closed bins: (0, 1/B], (1/B, 2/B], ... with 0 assigned to the first bin
    idx = np.ceil(conf * n_bins).astype(np.int64) - 1
    return np.clip(idx, 0, n_bins - 1)


def reliability_bins(conf: FloatArr, correct: NDArray[np.bool_], n_bins: int = N_BINS,
                     adaptive: bool = False) -> list[dict[str, float]]:
    if adaptive:
        order = np.argsort(conf, kind="stable")
        groups = np.array_split(order, n_bins)
    else:
        b = _bin_index(conf, n_bins)
        groups = [np.flatnonzero(b == i) for i in range(n_bins)]
    out = []
    for g in groups:
        if len(g) == 0:
            continue
        out.append({"count": len(g), "confidence": float(conf[g].mean()),
                    "accuracy": float(correct[g].mean()),
                    "lo": float(conf[g].min()), "hi": float(conf[g].max())})
    return out


def ece(conf: FloatArr, correct: NDArray[np.bool_], n_bins: int = N_BINS,
        adaptive: bool = False) -> float:
    n = len(conf)
    bins = reliability_bins(conf, correct, n_bins, adaptive)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["confidence"]) for b in bins))


def top_label_ece(P: FloatArr, y: IntArr, n_bins: int = N_BINS) -> float:
    return ece(P.max(axis=1), P.argmax(axis=1) == y, n_bins)


def classwise_ece(P: FloatArr, y: IntArr, n_bins: int = N_BINS) -> float:
    K = P.shape[1]
    return float(np.mean([ece(P[:, k], y == k, n_bins) for k in range(K)]))


def calibration_report(
    P: FloatArr, y: IntArr, valid: NDArray[np.bool_] | None = None
) -> dict[str, Any]:
    conf = P.max(axis=1)
    correct = P.argmax(axis=1) == y
    if valid is not None:
        correct = correct & valid
    return {
        "ece_top_label_15": ece(conf, correct, N_BINS),
        "ece_adaptive_15": ece(conf, correct, N_BINS, adaptive=True),
        "ece_classwise_15": classwise_ece(P, y),
        "mean_confidence": float(conf.mean()),
        "reliability": reliability_bins(conf, correct, N_BINS),
    }


class TemperatureScaler:
    """p = softmax(logits / T). Logits may be log-probabilities of any model."""

    def __init__(self) -> None:
        self.T: float | None = None

    def fit(self, logits: FloatArr, y: IntArr) -> TemperatureScaler:
        if len(y) == 0:
            raise ValueError("empty calibration set")

        def loss(logT: float) -> float:
            lp = log_softmax(logits / np.exp(logT), axis=1)
            return float(-lp[np.arange(len(y)), y].mean())

        res = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                              options={"xatol": 1e-6})
        self.T = float(np.exp(res.x))
        return self

    def transform(self, logits: FloatArr) -> FloatArr:
        if self.T is None:
            raise RuntimeError("not fitted")
        return np.asarray(np.exp(log_softmax(logits / self.T, axis=1)), dtype=np.float64)


def probs_to_logits(P: FloatArr, eps: float = 1e-12) -> FloatArr:
    return np.asarray(np.log(np.clip(P, eps, 1.0)), dtype=np.float64)
