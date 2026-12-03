from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from apex.evaluation import calibration as cal
from apex.evaluation import metrics as m
from apex.evaluation import selective as sel


def test_uniform_closed_forms() -> None:
    K, n = 5, 100
    P = np.full((n, K), 1 / K)
    y = np.arange(n) % K
    assert m.nll(P, y)["nll"] == pytest.approx(math.log(K))
    assert m.brier(P, y) == pytest.approx(1 - 1 / K)
    # argmax ties -> index 0, so accuracy == rate of y == 0
    assert m.accuracy(P, y) == pytest.approx(np.mean(y == 0))


def test_perfect_prediction() -> None:
    y = np.array([0, 2, 1])
    P = np.eye(3)[y]
    assert m.accuracy(P, y) == 1.0
    assert m.brier(P, y) == 0.0
    assert m.nll(P, y)["nll"] == pytest.approx(0.0)


def test_nll_clipping_reported() -> None:
    P = np.array([[1.0, 0.0]])
    r = m.nll(P, np.array([1]))
    assert r["clipped"] == 1 and r["nll"] == pytest.approx(-math.log(m.EPS))


def test_rejects_non_stochastic() -> None:
    with pytest.raises(ValueError):
        m.brier(np.array([[0.5, 0.6]]), np.array([0]))
    with pytest.raises(ValueError):
        m.brier(np.array([[np.nan, 1.0]]), np.array([0]))


def test_classification_report_matches_sklearn() -> None:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    pred = np.where(rng.random(300) < 0.6, y, rng.integers(0, 4, 300))
    r = m.classification_report(pred, y, 4)
    assert r["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert r["micro_f1"] == pytest.approx(f1_score(y, pred, average="micro"))
    assert r["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))


@st.composite
def prob_batches(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(1, 30))
    k = draw(st.integers(2, 6))
    raw = draw(arrays(np.float64, (n, k), elements=st.floats(0.01, 10)))
    y = draw(arrays(np.int64, (n,), elements=st.integers(0, k - 1)))
    return raw / raw.sum(axis=1, keepdims=True), y


@settings(max_examples=200, deadline=None)
@given(prob_batches())
def test_metric_bounds(batch: tuple[np.ndarray, np.ndarray]) -> None:
    P, y = batch
    assert 0 <= m.brier(P, y) <= 2
    assert m.nll(P, y)["nll"] >= 0
    assert 0 <= cal.top_label_ece(P, y) <= 1


@settings(max_examples=100, deadline=None)
@given(prob_batches())
def test_brier_is_proper_in_expectation(batch: tuple[np.ndarray, np.ndarray]) -> None:
    """For any true q, E_{y~q} Brier(p, y) is minimized at p = q (strict propriety)."""
    P, _ = batch
    q = P[0]
    K = len(q)
    def expected(p: np.ndarray) -> float:
        return sum(q[k] * m.brier(p[None, :], np.array([k])) for k in range(K))
    base = expected(q)
    rng = np.random.default_rng(0)
    for _ in range(5):
        r = rng.dirichlet(np.ones(K))
        assert expected(r) >= base - 1e-12


def test_ece_perfectly_calibrated_bins() -> None:
    conf = np.array([0.8] * 10)
    correct = np.array([True] * 8 + [False] * 2)
    assert cal.ece(conf, correct) == pytest.approx(0.0)
    assert cal.ece(np.array([1.0, 1.0]), np.array([False, False])) == pytest.approx(1.0)


def test_ece_bin_edges_right_closed() -> None:
    b = cal._bin_index(np.array([0.0, 1 / 15, 1 / 15 + 1e-9, 1.0]), 15)
    assert b.tolist() == [0, 0, 1, 14]


def test_temperature_scaling_recovers_temperature() -> None:
    rng = np.random.default_rng(1)
    n, K, T = 20000, 4, 2.5
    true_logits = rng.normal(0, 3, size=(n, K))
    p = np.exp(true_logits - true_logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=row) for row in p])
    ts = cal.TemperatureScaler().fit(true_logits * T, y)  # model is overconfident by T
    assert pytest.approx(T, rel=0.05) == ts.T


def test_risk_coverage_and_aurc() -> None:
    score = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, True])
    cov, risk = sel.risk_coverage(score, correct)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 1 / 4])
    assert sel.aurc(score, correct) == pytest.approx((0 + 0 + 1 / 3 + 1 / 4) / 4)
    assert sel.oracle_aurc(correct) == pytest.approx((0 + 0 + 0 + 1 / 4) / 4)
    assert sel.accuracy_at_coverage(score, correct, 0.5) == 1.0
    assert sel.coverage_at_risk(score, correct, 0.0) == 0.5


def test_multilabel_not_normalized() -> None:
    Q = np.array([[0.9, 0.8], [0.1, 0.2]])
    Y = np.array([[1, 1], [0, 0]])
    r = m.multilabel_metrics(Q, Y)
    assert r["subset_accuracy"] == 1.0 and r["hamming_loss"] == 0.0


def test_ordinal_mae() -> None:
    P = np.array([[0.0, 0.5, 0.5]])
    r = m.ordinal_mae(P, np.array([2]))
    assert r["mae_argmax"] == 1.0 and r["mae_expected"] == pytest.approx(0.5)
