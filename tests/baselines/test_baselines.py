from __future__ import annotations

import math

import numpy as np
import pytest

from apex.baselines.base import LeakageError
from apex.baselines.classical import TfidfLogRegBaseline
from apex.baselines.jev import JevAdapter, JevConfig, build_payload
from apex.baselines.majority import PriorBaseline
from apex.baselines.random import UniformBaseline
from apex.baselines.symbolic import SymbolicOracle, TemplateParserPipeline
from apex.evaluation.runner import SealedSplitError, run_predictions, score
from apex.schemas.decision import DecisionExample, Split
from apex.schemas.prediction import PredictionStatus


def _split(pool: list[DecisionExample], s: Split) -> list[DecisionExample]:
    return [e for e in pool if e.metadata.split is s]


def test_uniform_scores_match_closed_form(small_pool: list[DecisionExample]) -> None:
    dev = [e for e in small_pool if e.metadata.split is not Split.TEST]
    preds, _ = run_predictions(UniformBaseline(), dev)
    r = score(dev, preds)
    assert r["full_coverage"]["nll"]["nll"] == pytest.approx(math.log(5))
    assert r["full_coverage"]["brier"] == pytest.approx(0.8)
    assert r["invalid_rate"] == 0


def test_fit_guard_rejects_non_train(small_pool: list[DecisionExample]) -> None:
    dev = _split(small_pool, Split.DEVELOPMENT) or small_pool[:1]
    with pytest.raises(LeakageError):
        PriorBaseline().fit([e for e in small_pool if e.metadata.split is not Split.TRAIN])
    with pytest.raises(LeakageError):
        TemplateParserPipeline().fit(_split(small_pool, Split.TRAIN), dev)


def test_runner_refuses_sealed_split(small_pool: list[DecisionExample]) -> None:
    test = _split(small_pool, Split.TEST)
    assert test, "fixture should contain some test-split examples"
    with pytest.raises(SealedSplitError):
        run_predictions(UniformBaseline(), test)


def test_oracle_is_exact(small_pool: list[DecisionExample]) -> None:
    o = SymbolicOracle.from_examples(small_pool)
    assert all(o.answer(e.to_request()) == e.target.correct_option_ids[0] for e in small_pool)


def test_invalid_predictions_scored_not_dropped(small_pool: list[DecisionExample]) -> None:
    class Broken:
        model_id = "broken"
        def capabilities(self):  # type: ignore[no-untyped-def]
            return None
        def predict(self, request):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")
    dev = [e for e in small_pool if e.metadata.split is Split.TRAIN][:20]
    preds, _ = run_predictions(Broken(), dev)  # type: ignore[arg-type]
    r = score(dev, preds)
    assert r["n"] == 20 and r["invalid_rate"] == 1.0
    assert r["full_coverage"]["accuracy"] == 0.0
    assert r["full_coverage"]["nll"]["nll"] == pytest.approx(math.log(5))


def test_classical_beats_uniform_on_train(small_pool: list[DecisionExample]) -> None:
    tr = _split(small_pool, Split.TRAIN)
    m = TfidfLogRegBaseline()
    m.fit(tr)
    preds, _ = run_predictions(m, tr)
    assert score(tr, preds)["full_coverage"]["accuracy"] > 0.3


# ---------------- Jev adapter: MOCK fixtures only (no network, no credentials) -------------
def _mock_ok(payload: dict) -> dict:
    names = list(payload["questions"]["answer"]["criteria"])
    probs = dict.fromkeys(names, 0.1)
    probs[names[0]] = 1 - 0.1 * (len(names) - 1)
    return {"id": "mock-1", "model": payload["model"],
            "answers": {"answer": {"type": "choice", "choice": names[0],
                                   "confidence": probs[names[0]],
                                   "probabilities": probs}},
            "usage": {"input_tokens": 10, "output_tokens": 0, "cost": 0.0}}


def test_jev_blocked_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from apex.baselines.base import BlockedError
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(BlockedError):
        JevAdapter()


def test_jev_payload_and_parse_mock(small_pool: list[DecisionExample]) -> None:
    ex = small_pool[0]
    req = ex.to_request()
    payload = build_payload(req, JevConfig())
    assert set(payload) == {"model", "state", "questions"}
    assert payload["questions"]["answer"]["type"] == "choice"
    assert "correct" not in str(payload)
    pred = JevAdapter(transport=_mock_ok).predict(req)
    assert pred.status is PredictionStatus.OK and pred.telemetry.mocked
    assert set(pred.probabilities) == set(req.input.option_ids)
    assert np.isclose(sum(pred.probabilities.values()), 1.0)


def test_jev_malformed_and_refusal_are_not_coerced(small_pool: list[DecisionExample]) -> None:
    req = small_pool[0].to_request()
    refusal = JevAdapter(transport=lambda p: {"answers": {"answer": {"type": "refusal"}},
                                              "usage": {}}).predict(req)
    assert refusal.status is PredictionStatus.REFUSAL
    bad = JevAdapter(transport=lambda p: {"answers": {"answer": {"type": "choice",
                                                                 "probabilities": {"zzz": 1}}},
                                          "usage": {}}).predict(req)
    assert bad.status is PredictionStatus.INVALID
