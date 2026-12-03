"""Statistical utilities for paired model comparison.

Primary confirmatory procedure (see research/preregistration.md):
cluster-aware paired bootstrap of Delta = mean(c_A - c_B), with clusters = structure
groups (or scenario templates). The CI is a percentile interval with B = 10,000 resamples,
using the ratio estimator sum(d) / sum(n) over resampled clusters. Exact McNemar is a
secondary sensitivity analysis. It assumes independent examples, and is anti-
conservative under clustering.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArr = NDArray[np.float64]


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(correct_a: NDArray[np.bool_], correct_b: NDArray[np.bool_]) -> dict[str, Any]:
    """Two-sided exact McNemar (binomial on discordant pairs) plus the one-sided p for A > B."""
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_two_sided": 1.0, "p_one_sided_a_better": 1.0}
    p2 = float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    p1 = float(stats.binom.sf(b - 1, n, 0.5))  # P(X >= b)
    return {"b": b, "c": c, "p_two_sided": p2, "p_one_sided_a_better": p1}


def paired_bootstrap(
    d: FloatArr,
    clusters: Sequence[Any] | None = None,
    n_boot: int = 10_000,
    conf: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap CI for mean(d), where d_i is a per-example paired difference.

    With ``clusters``, whole clusters are resampled (cluster bootstrap), which accounts for
    within-cluster dependence. ``p_one_sided`` is the bootstrap proportion of Delta* <= 0,
    an approximate one-sided p-value for H0: Delta <= 0.
    """
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(axis=1)
        n_units = len(d)
    else:
        _, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
        sums = np.bincount(inv, weights=d)
        counts = np.bincount(inv).astype(float)
        G = len(sums)
        pick = rng.integers(0, G, size=(n_boot, G))
        boots = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
        n_units = G
    alpha = 1 - conf
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": float(d.mean()),
        "ci": [float(lo), float(hi)],
        "conf": conf,
        "n_boot": n_boot,
        "n_resampling_units": int(n_units),
        "clustered": clusters is not None,
        "p_one_sided": float(np.mean(boots <= 0.0)),
        "se": float(boots.std(ddof=1)),
    }


def paired_metric_difference(
    loss_a: FloatArr, loss_b: FloatArr, clusters: Sequence[Any] | None = None, **kw: Any
) -> dict[str, Any]:
    """Difference of per-example losses (A - B); negative favours A for losses."""
    return paired_bootstrap(np.asarray(loss_a) - np.asarray(loss_b), clusters, **kw)


def holm_bonferroni(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    still = True
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rej = still and p <= alpha / (m - i)
        still = rej
        out[name] = {"p": p, "p_adjusted": adj, "reject": rej}
    return out


def cohens_h(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def required_n_paired_accuracy(
    delta: float, discordance: float, alpha: float = 0.025, power: float = 0.8,
    cluster_size: float = 1.0, icc: float = 0.0,
) -> dict[str, float]:
    """Normal-approximation sample size for a one-sided paired accuracy test.

    d_i in {-1, 0, 1}, E[d] = delta, Var(d) = discordance - delta^2. The design effect
    DEFF = 1 + (m - 1) * ICC inflates variance for clusters of size m. ``alpha`` is
    one-sided.
    """
    if not 0 < delta < discordance <= 1:
        raise ValueError("need 0 < delta < discordance <= 1")
    var = discordance - delta**2
    deff = 1 + (cluster_size - 1) * icc
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    n = z * z * var * deff / delta**2
    return {"n_examples": math.ceil(n), "design_effect": deff, "var_d": var}


def simulate_power(
    delta: float, discordance: float, n_clusters: int, cluster_size: int, icc: float,
    alpha: float = 0.025, n_sim: int = 400, n_boot: int = 1000, seed: int = 0,
) -> float:
    """Monte-Carlo power of the cluster-bootstrap test under a latent cluster effect.

    Within each cluster the discordant-in-favour probability is shifted by a
    cluster-level normal effect on the logit scale. ``icc`` is approximate.
    """
    rng = np.random.default_rng(seed)
    q_plus = (discordance + delta) / 2
    q_minus = (discordance - delta) / 2
    sd = math.sqrt(icc / (1 - icc)) * math.pi / math.sqrt(3) if icc > 0 else 0.0
    rejections = 0
    for s in range(n_sim):
        u = rng.normal(0, sd, size=n_clusters)
        d_all = []
        cl = []
        for g in range(n_clusters):
            # tilt P(+1) vs P(-1) within the discordant mass via a logit shift
            base = math.log(q_plus / q_minus)
            pp = discordance / (1 + math.exp(-(base + u[g])))
            pm = discordance - pp
            draws = rng.choice([1.0, -1.0, 0.0], size=cluster_size, p=[pp, pm, 1 - discordance])
            d_all.append(draws)
            cl += [g] * cluster_size
        res = paired_bootstrap(np.concatenate(d_all), cl, n_boot=n_boot,
                               conf=1 - 2 * alpha, seed=seed + s)
        rejections += res["ci"][0] > 0
    return rejections / n_sim


def seed_summary(values: Sequence[float]) -> dict[str, float | int]:
    v = np.asarray(values, dtype=float)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    return {"n_seeds": n, "mean": float(v.mean()), "sd": sd, "ci95_half_width": half}


def bootstrap_metric(
    fn: Callable[[NDArray[np.int64]], float], n: int, n_boot: int = 2000, seed: int = 0,
    conf: float = 0.95,
) -> list[float]:
    """Percentile CI for an arbitrary metric fn(index_array) by example resampling."""
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, size=n)) for _ in range(n_boot)]
    a = 1 - conf
    return [float(np.quantile(vals, a / 2)), float(np.quantile(vals, 1 - a / 2))]
