from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from apex.evaluation import coherence as coh
from apex.evaluation import statistics as st


def test_wilson_matches_reference() -> None:
    lo, hi = st.wilson_interval(30, 100)
    ref = sps.binomtest(30, 100).proportion_ci(confidence_level=0.95, method="wilson")
    assert (lo, hi) == pytest.approx((ref.low, ref.high))


def test_wilson_known_values() -> None:
    # Hand-checked: k=30, n=100, z=1.959964 -> (0.2189, 0.3958)
    lo, hi = st.wilson_interval(30, 100)
    assert lo == pytest.approx(0.21886, abs=1e-4) and hi == pytest.approx(0.39576, abs=1e-4)


def test_mcnemar_exact() -> None:
    a = np.array([True] * 10 + [False] * 2 + [True] * 50)
    b = np.array([False] * 10 + [True] * 2 + [True] * 50)
    r = st.mcnemar_exact(a, b)
    assert (r["b"], r["c"]) == (10, 2)
    assert r["p_two_sided"] == pytest.approx(sps.binomtest(2, 12, 0.5).pvalue)
    assert r["p_one_sided_a_better"] == pytest.approx(
        sps.binomtest(10, 12, 0.5, alternative="greater").pvalue)


def test_holm() -> None:
    r = st.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
    assert r["a"]["reject"] and not r["c"]["reject"] and not r["b"]["reject"]
    assert r["a"]["p_adjusted"] == pytest.approx(0.03)
    assert r["c"]["p_adjusted"] == pytest.approx(0.06)
    assert r["b"]["p_adjusted"] == pytest.approx(0.06)


def test_bootstrap_coverage_iid() -> None:
    """95% bootstrap CI should cover the true mean ~95% of the time (loose check)."""
    rng = np.random.default_rng(0)
    hits = 0
    for s in range(200):
        d = rng.choice([1.0, -1.0, 0.0], size=300, p=[0.15, 0.10, 0.75])
        r = st.paired_bootstrap(d, n_boot=1000, seed=s)
        hits += r["ci"][0] <= 0.05 <= r["ci"][1]
    assert 0.88 <= hits / 200 <= 0.99


def test_cluster_bootstrap_wider_under_clustering() -> None:
    rng = np.random.default_rng(1)
    G, m = 40, 25
    effects = rng.normal(0, 0.5, G)
    d = np.concatenate([np.clip(e + rng.normal(0, 0.3, m), -1, 1) for e in effects])
    cl = np.repeat(np.arange(G), m)
    naive = st.paired_bootstrap(d, n_boot=2000)
    clus = st.paired_bootstrap(d, cl, n_boot=2000)
    assert clus["se"] > 2 * naive["se"]
    assert clus["n_resampling_units"] == G


def test_required_n_and_simulated_power_agree_roughly() -> None:
    req = st.required_n_paired_accuracy(delta=0.05, discordance=0.2, alpha=0.025, power=0.8)
    n = req["n_examples"]
    assert 500 < n < 800  # (1.96+0.84)^2 * 0.1975 / 0.0025 ≈ 620
    pw = st.simulate_power(0.05, 0.2, n_clusters=n, cluster_size=1, icc=0.0, n_sim=150,
                           n_boot=500)
    assert 0.65 <= pw <= 0.92


def test_coherence() -> None:
    assert coh.complement_violation(0.7, 0.3) == pytest.approx(0)
    assert coh.entailment_violation(0.6, 0.4) == pytest.approx(0.2)
    pairs = [({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}),
             ({"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9})]
    r = coh.permutation_consistency(pairs)
    assert r["pass_rate"] == 0.5 and r["argmax_flip_rate"] == 0.5
