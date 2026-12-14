"""B2: classical option-scoring baseline (TF-IDF + logistic regression, conditional logit).

For each (request, option) pair, features are built from the *model-visible* request:

* TF-IDF (word 1-2 grams) of the "option context": every state line that mentions the
  option text, plus the question. Mentions are replaced by a placeholder token so the
  model cannot memorize specific values.
* Dense features: is-undetermined option, log mention count, whether the option co-occurs
  with the queried entity, normalized rank of the option's latest co-occurring timestamp,
  and relative position of its last mention.

A binary L2-regularized logistic regression is trained on (pair -> is_gold) with the
train split only. At inference the per-option decision scores are softmaxed within a
request (a conditional-logit approximation). The temperature is then fit on the
calibration split. This respects the task structure: variable option sets, shuffled
option ids.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from apex.baselines.base import Capabilities, guard_fit_data, ok
from apex.baselines.symbolic import _query_terms
from apex.data.renderers import RULES_PREAMBLE, UNDETERMINED_TEXT
from apex.evaluation.calibration import TemperatureScaler
from apex.schemas.decision import DecisionExample, DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction

_TS = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")


def _option_rows(request: DecisionRequest) -> tuple[list[str], NDArray[np.float64]]:
    body = request.input.state.replace(RULES_PREAMBLE, "")
    lines = [ln for ln in body.splitlines() if ln.strip()]
    terms = _query_terms(request)
    ent = terms[0] if terms else ""
    texts, dense = [], []
    all_ts = sorted({t for ln in lines for t in _TS.findall(ln)})
    for o in request.input.options:
        is_und = o.text == UNDETERMINED_TEXT
        if is_und:
            ctx_lines: list[int] = []
            co: list[int] = []
        else:
            pat = re.compile(rf"\b{re.escape(o.text)}\b")
            ctx_lines = [i for i, ln in enumerate(lines) if pat.search(ln)]
            co = [i for i in ctx_lines if ent and ent in lines[i]]
        ctx = " ".join(
            re.sub(rf"\b{re.escape(o.text)}\b", " OPTVAL ", lines[i]) if not is_und else ""
            for i in ctx_lines
        )
        ctx = _TS.sub(" TS ", ctx)
        texts.append(("UNDETERMINED " if is_und else "") + ctx + " || " + request.input.question)
        co_ts = [t for i in co for t in _TS.findall(lines[i])[:1]]
        latest_rank = (all_ts.index(max(co_ts)) + 1) / len(all_ts) if co_ts and all_ts else 0.0
        dense.append([
            float(is_und),
            float(np.log1p(len(ctx_lines))),
            float(len(co) > 0),
            latest_rank,
            (max(ctx_lines) + 1) / len(lines) if ctx_lines and lines else 0.0,
        ])
    return texts, np.asarray(dense, dtype=float)


class TfidfLogRegBaseline:
    model_id = "b2-tfidf-logreg"

    def __init__(self, C: float = 1.0, seed: int = 0, calibrate: bool = True) -> None:
        self.C = C
        self.seed = seed
        self.calibrate = calibrate
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                   token_pattern=r"(?u)\b[\w\-\>]+\b")
        self.clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        self.scaler: TemperatureScaler | None = None

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL}), requires_training=True)

    def _design(self, requests: Sequence[DecisionRequest], fit: bool = False):  # type: ignore[no-untyped-def]
        texts, dense, groups = [], [], []
        for g, r in enumerate(requests):
            t, d = _option_rows(r)
            texts += t
            dense.append(d)
            groups += [g] * len(t)
        X_t = self.vec.fit_transform(texts) if fit else self.vec.transform(texts)
        X = hstack([X_t, csr_matrix(np.vstack(dense))]).tocsr()
        return X, np.asarray(groups)

    def _logits(self, requests: Sequence[DecisionRequest]) -> list[NDArray[np.float64]]:
        X, groups = self._design(requests)
        s = self.clf.decision_function(X)
        return [s[groups == g] for g in range(len(requests))]

    def fit(self, train: Sequence[DecisionExample],
            calibration: Sequence[DecisionExample] = ()) -> None:
        guard_fit_data(train, calibration)
        reqs = [ex.to_request() for ex in train]
        X, _ = self._design(reqs, fit=True)
        y = np.concatenate([
            [1 if o.id == ex.target.correct_option_ids[0] else 0 for o in ex.input.options]
            for ex in train
        ])
        self.clf.fit(X, y)
        if self.calibrate and calibration:
            logits = self._logits([ex.to_request() for ex in calibration])
            K = {len(z) for z in logits}
            if len(K) != 1:
                raise ValueError("temperature scaling requires a fixed option count")
            yc = np.array([[o.id for o in ex.input.options].index(ex.target.correct_option_ids[0])
                           for ex in calibration])
            self.scaler = TemperatureScaler().fit(np.vstack(logits), yc)

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        z = self._logits([request])[0]
        T = self.scaler.T if self.scaler and self.scaler.T else 1.0
        z = z / T
        p = np.exp(z - z.max())
        p /= p.sum()
        return ok(request, self.model_id, {o.id: float(v) for o, v in
                                           zip(request.input.options, p, strict=True)})
