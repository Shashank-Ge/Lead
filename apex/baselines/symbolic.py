"""Symbolic baselines.

* ``SymbolicOracle`` (B7, E007): receives the gold structured program through an
  explicit *privileged* channel and solves it with the independent replay engine. It is a
  diagnostic upper bound and ground-truth check. It is NOT comparable to text-only models.
* ``TemplateParserPipeline`` (E008): text -> events via a hand-written parser for the
  in-distribution template set A, then the symbolic replay engine. It reads only the
  model-visible request. It tests the adversarial-review hypothesis that APEX-T (in
  distribution) is solvable by "conventional extraction + deterministic state machine".
  The parser is template-specific by construction, so it bounds what template
  exploitation achieves and is not a general extraction system.
* Shortcut probes (E011 diagnostics): ``LastMentionHeuristic`` and ``NaiveRecencyHeuristic``.
  These measure how much of the benchmark falls to surface heuristics that ignore the
  semantics.

The deterministic systems output a one-hot answer smoothed by a confidence c, which is
fitted on the calibration split as a Laplace-smoothed accuracy:
p(answer) = c, others (1 - c) / (K - 1).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

from apex.baselines.base import Capabilities, guard_fit_data, ok
from apex.data.event_generator import SOURCES
from apex.data.reference_replay import replay
from apex.data.renderers import BASE_TIME, RULES_PREAMBLE, UNDETERMINED_TEXT
from apex.data.state_machine import (
    CancelEvent,
    Condition,
    Event,
    Program,
    Query,
    Resolved,
    SetEvent,
    Status,
)
from apex.schemas.decision import DecisionExample, DecisionRequest, TaskType
from apex.schemas.prediction import DecisionPrediction, PredictionStatus

_TS = r"(?P<t>\d{4}-\d{2}-\d{2} \d{2}:\d{2})"
_REF = r"\((?P<ref>U-\d+)\)"
_ENT = r"(?P<ent>[A-Z][a-z]+ \d+)"
_CENT = r"(?P<cent>[A-Z][a-z]+ \d+)"


def _minutes(t: str) -> int:
    return int((datetime.strptime(t, "%Y-%m-%d %H:%M") - BASE_TIME).total_seconds() // 60)


def _resolved_to_option(request: DecisionRequest, r: Resolved) -> str | None:
    want = UNDETERMINED_TEXT if isinstance(r, Status) else r
    for o in request.input.options:
        if o.text == want:
            return o.id
    return None


def _smoothed(request: DecisionRequest, model_id: str, oid: str | None, c: float,
              **tel: object) -> DecisionPrediction:
    ids = request.input.option_ids
    if oid is None:
        return ok(request, model_id, {i: 1 / len(ids) for i in ids}, **tel)
    rest = (1 - c) / (len(ids) - 1)
    return ok(request, model_id, {i: c if i == oid else rest for i in ids}, **tel)


class _ConfidenceFitted:
    model_id = "abstract"
    confidence: float = 0.9

    def answer(self, request: DecisionRequest) -> str | None:
        raise NotImplementedError

    def fit(self, train: Sequence[DecisionExample],
            calibration: Sequence[DecisionExample] = ()) -> None:
        guard_fit_data(train, calibration)
        if not calibration:
            return
        hits = sum(self.answer(ex.to_request()) == ex.target.correct_option_ids[0]
                   for ex in calibration)
        self.confidence = (hits + 1) / (len(calibration) + 2)

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        return _smoothed(request, self.model_id, self.answer(request), self.confidence)


class SymbolicOracle(_ConfidenceFitted):
    """Privileged: reads gold programs from evaluation metadata. Diagnostic only."""

    model_id = "b7-symbolic-oracle-PRIVILEGED"

    def __init__(self, programs_by_request: Mapping[str, Program]) -> None:
        self._programs = dict(programs_by_request)
        self.confidence = 1.0 - 1e-6

    @staticmethod
    def from_examples(examples: Sequence[DecisionExample]) -> SymbolicOracle:
        progs = {}
        for ex in examples:
            ann = ex.metadata.annotation or {}
            if "program" in ann:
                progs[ex.request_id] = Program.from_dict(ann["program"])
        return SymbolicOracle(progs)

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL}), privileged_inputs=True,
                            notes="Receives gold structured events. Not comparable to text-only.")

    def fit(self, train: Sequence[DecisionExample],
            calibration: Sequence[DecisionExample] = ()) -> None:
        guard_fit_data(train, calibration)  # no fitting: the oracle is exact by design

    def answer(self, request: DecisionRequest) -> str | None:
        prog = self._programs.get(request.request_id)
        return None if prog is None else _resolved_to_option(request, replay(prog))


# --------------------------------------------------------------- template parser (set A)
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("cond", re.compile(rf"^\[{_TS}\] {_REF} If {_CENT}'s (?P<cprop>\w+) is (?P<cval>.+?) at "
                        rf"that time, {_ENT}'s (?P<prop>\w+) becomes (?P<val>.+)\.$")),
    ("cond", re.compile(rf"^\[{_TS}\] {_REF} Conditional update: {_ENT} (?P<prop>\w+) -> "
                        rf"(?P<val>.+?), only if {_CENT} (?P<cprop>\w+) is (?P<cval>.+)\.$")),
    ("temp", re.compile(rf"^\[{_TS}\] {_REF} {_ENT}'s (?P<prop>\w+) is temporarily (?P<val>.+?) "
                        r"until (?P<until>\d{4}-\d{2}-\d{2} \d{2}:\d{2})\.$")),
    ("temp", re.compile(rf"^\[{_TS}\] {_REF} Temporary: {_ENT} (?P<prop>\w+) -> (?P<val>.+?) "
                        r"\(ends (?P<until>\d{4}-\d{2}-\d{2} \d{2}:\d{2})\)\.$")),
    ("cancel", re.compile(rf"^\[{_TS}\] {_REF} Record (?P<target>U-\d+) is cancelled\.$")),
    ("cancel", re.compile(rf"^\[{_TS}\] {_REF} Reversal: record (?P<target>U-\d+) is void\.$")),
    ("set", re.compile(rf"^\[{_TS}\] {_REF} {_ENT} (?P<prop>\w+) set to (?P<val>.+)\.$")),
    ("set", re.compile(rf"^\[{_TS}\] {_REF} Update: the (?P<prop>\w+) of {_ENT} is now "
                       r"(?P<val>.+)\.$")),
    ("set", re.compile(rf"^\[{_TS}\] {_REF} {_ENT}: (?P<prop>\w+) -> (?P<val>.+)\.$")),
    ("summary", re.compile(rf"^Snapshot as of {_TS}: {_ENT} (?P<prop>\w+) = (?P<val>.+)\.$")),
]
_DOC = re.compile(r"^=== Document \d+: (?P<src>.+) ===$")
_QUESTIONS = [
    re.compile(rf"^As of {_TS}, what is the (?P<prop>\w+) of {_ENT}\?$"),
    re.compile(rf"^What was {_ENT}'s (?P<prop>\w+) at {_TS}\?$"),
]


class ParseError(ValueError):
    pass


def parse_request(request: DecisionRequest) -> Program:
    body = request.input.state.replace(RULES_PREAMBLE, "")
    events: list[Event] = []
    src = "operations log"
    n_summary = 0
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _DOC.match(line)
        if m:
            src = m["src"]
            if src not in SOURCES:
                raise ParseError(f"unknown source {src!r}")
            continue
        for kind, pat in _PATTERNS:
            m = pat.match(line)
            if not m:
                continue
            t = _minutes(m["t"])
            auth = SOURCES[src]
            if kind == "cancel":
                events.append(CancelEvent(m["ref"], m["target"], t, src))
            elif kind == "summary":
                n_summary += 1
                events.append(SetEvent(f"summary-{n_summary}", m["ent"], m["prop"], m["val"], t,
                                       auth, source=src))
            else:
                cond = (Condition(m["cent"], m["cprop"], m["cval"]) if kind == "cond" else None)
                until = _minutes(m["until"]) if kind == "temp" else None
                events.append(SetEvent(m["ref"], m["ent"], m["prop"], m["val"], t, auth,
                                       until=until, condition=cond, source=src))
            break
        else:
            raise ParseError(f"unparsed line: {line[:80]!r}")
    for qp in _QUESTIONS:
        m = qp.match(request.input.question)
        if m:
            return Program(events=tuple(events), query=Query(m["ent"], m["prop"], _minutes(m["t"])))
    raise ParseError(f"unparsed question: {request.input.question!r}")


class TemplateParserPipeline(_ConfidenceFitted):
    model_id = "e008-template-parser+symbolic"

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL}),
                            notes="Hand-written parser for template set A; text-only input.")

    def answer(self, request: DecisionRequest) -> str | None:
        try:
            return _resolved_to_option(request, replay(parse_request(request)))
        except (ParseError, ValueError):
            return None

    def predict(self, request: DecisionRequest) -> DecisionPrediction:
        oid = self.answer(request)
        pred = _smoothed(request, self.model_id, oid, self.confidence)
        if oid is None:  # parse failure is reported as invalid, not silently uniform
            return pred.model_copy(update={"status": PredictionStatus.INVALID,
                                           "error": "parse_failure"})
        return pred


# ------------------------------------------------------------------- shortcut probes
_LINE_TS = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")


def _query_terms(request: DecisionRequest) -> tuple[str, str] | None:
    for qp in _QUESTIONS:
        m = qp.match(request.input.question)
        if m:
            return m["ent"], m["prop"]
    m = re.search(r"([A-Z][a-z]+ \d+)", request.input.question)
    return (m.group(1), "") if m else None


def _value_options(request: DecisionRequest) -> list[tuple[str, str]]:
    return [(o.id, o.text) for o in request.input.options if o.text != UNDETERMINED_TEXT]


def _last_option_in(text: str, options: list[tuple[str, str]]) -> str | None:
    best, pos = None, -1
    for oid, t in options:
        i = text.rfind(t)
        if i > pos:
            best, pos = oid, i
    return best


class LastMentionHeuristic(_ConfidenceFitted):
    """Pick the value option mentioned last in the listing (ignores time and semantics)."""

    model_id = "probe-last-mention"

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL}))

    def answer(self, request: DecisionRequest) -> str | None:
        terms = _query_terms(request)
        body = request.input.state.replace(RULES_PREAMBLE, "")
        lines = [ln for ln in body.splitlines() if terms is None or terms[0] in ln]
        return _last_option_in("\n".join(lines), _value_options(request))


class NaiveRecencyHeuristic(_ConfidenceFitted):
    """Latest-timestamped line mentioning the queried entity and property.

    Ignores cancellation, conditions, expiry, authority and the query time.
    """

    model_id = "probe-naive-recency"

    def capabilities(self) -> Capabilities:
        return Capabilities(task_types=frozenset({TaskType.CATEGORICAL}))

    def answer(self, request: DecisionRequest) -> str | None:
        terms = _query_terms(request)
        if terms is None:
            return None
        ent, prop = terms
        body = request.input.state.replace(RULES_PREAMBLE, "")
        best: tuple[str, str] | None = None
        for ln in body.splitlines():
            if ent in ln and prop in ln:
                ts = _LINE_TS.findall(ln)
                if ts and (best is None or ts[0] >= best[0]):
                    best = (ts[0], ln)
        if best is None:
            return next(o.id for o in request.input.options if o.text == UNDETERMINED_TEXT)
        line = best[1]
        tail = line.split(ent, 1)[-1]  # value usually follows the entity mention
        return _last_option_in(tail, _value_options(request)) or \
            _last_option_in(line, _value_options(request))


PROBES: dict[str, Callable[[], _ConfidenceFitted]] = {
    "last_mention": LastMentionHeuristic,
    "naive_recency": NaiveRecencyHeuristic,
}
