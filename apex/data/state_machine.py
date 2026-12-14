"""APEX-T formal state semantics: declarative resolution engine (label source).

Formal model (see research/apex-t-specification.md, section 2)
--------------------------------------------------------------
A *program* is a finite set of events E plus a query (u, k, t_q). Time is integer
minutes. Ingestion order is a presentation property only and has **no** semantic effect.

Event types:

* ``SetEvent`` e = (id, u, k, v, tau_e, alpha_e, until_e, cond_e): asserts u.k = v from
  effective time tau_e, with source authority alpha_e. If until_e is given, the
  assertion holds on [tau_e, until_e). An optional condition cond_e = (u', k', v')
  makes e apply only if u'.k' = v' holds immediately before tau_e.
* ``CancelEvent`` c = (id, target, tau_c): from tau_c on, the target set event no longer
  asserts anything. Cancellation is not retroactive: queries at t < tau_c and
  conditions evaluated before tau_c still see the target.

Resolution of u.k at time t (``value_at``):

1. Candidates C = { e : e.u = u, e.k = k, tau_e <= t, not cancelled by t, t < until_e }.
   (For the strict variant, "just before t": tau_e < t, cancelled iff tau_c < t, and
   t <= until_e.)
2. The applicability of each candidate is three-valued (True / False / Indeterminate).
   A condition is True iff the conditioned key resolves (strictly before tau_e) to
   exactly v'. It is False if it resolves to a different concrete value, and
   Indeterminate if it resolves to UNKNOWN, CONFLICT or INDETERMINATE.
3. Order candidates by precedence key (tau_e, alpha_e). Inspect precedence groups from
   highest to lowest and drop False candidates. The first non-empty group decides:
   any Indeterminate member gives INDETERMINATE, one distinct value gives that value,
   several distinct values give CONFLICT.
4. No candidates gives UNKNOWN.

The answer is the resolved value if concrete. Otherwise it is the "cannot be
determined" option.

An independently written operational replay (``apex.data.reference_replay``) is
differentially tested against this engine.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Status(StrEnum):
    UNKNOWN = "UNKNOWN"  # no applicable assertion (missing information)
    CONFLICT = "CONFLICT"  # equal-precedence assertions disagree
    INDETERMINATE = "INDETERMINATE"  # winner depends on an undeterminable condition


Resolved = str | Status


@dataclass(frozen=True)
class Condition:
    entity: str
    prop: str
    value: str


@dataclass(frozen=True)
class SetEvent:
    id: str
    entity: str
    prop: str
    value: str
    time: int
    authority: int = 1
    until: int | None = None
    condition: Condition | None = None
    source: str = "log"

    def __post_init__(self) -> None:
        if self.value in {s.value for s in Status}:
            raise ValueError(f"{self.id}: value {self.value!r} collides with a reserved status")
        if self.until is not None and self.until <= self.time:
            raise ValueError(f"{self.id}: until ({self.until}) must exceed time ({self.time})")


@dataclass(frozen=True)
class CancelEvent:
    id: str
    target: str
    time: int
    source: str = "log"


Event = SetEvent | CancelEvent


@dataclass(frozen=True)
class Query:
    entity: str
    prop: str
    time: int


@dataclass(frozen=True)
class Program:
    """Events in *ingestion* order, plus a query."""

    events: tuple[Event, ...]
    query: Query
    sources: dict[str, int] = field(default_factory=dict)  # source -> authority (documentation)

    def __post_init__(self) -> None:
        ids = [e.id for e in self.events]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate event ids")
        set_ids = {e.id for e in self.events if isinstance(e, SetEvent)}
        for e in self.events:
            if isinstance(e, CancelEvent) and e.target not in set_ids:
                raise ValueError(f"cancel {e.id} targets unknown/non-set event {e.target}")

    def to_dict(self) -> dict[str, Any]:
        def ev(e: Event) -> dict[str, Any]:
            if isinstance(e, SetEvent):
                return {
                    "type": "set", "id": e.id, "entity": e.entity, "prop": e.prop,
                    "value": e.value, "time": e.time, "authority": e.authority,
                    "until": e.until, "source": e.source,
                    "condition": None if e.condition is None else {
                        "entity": e.condition.entity, "prop": e.condition.prop,
                        "value": e.condition.value},
                }
            return {"type": "cancel", "id": e.id, "target": e.target, "time": e.time,
                    "source": e.source}

        return {
            "events": [ev(e) for e in self.events],
            "query": {"entity": self.query.entity, "prop": self.query.prop,
                      "time": self.query.time},
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Program:
        evs: list[Event] = []
        for r in d["events"]:
            if r["type"] == "set":
                c = r.get("condition")
                evs.append(SetEvent(
                    id=r["id"], entity=r["entity"], prop=r["prop"], value=r["value"],
                    time=r["time"], authority=r["authority"], until=r.get("until"),
                    source=r.get("source", "log"),
                    condition=None if c is None else Condition(c["entity"], c["prop"], c["value"]),
                ))
            else:
                evs.append(CancelEvent(id=r["id"], target=r["target"], time=r["time"],
                                       source=r.get("source", "log")))
        q = d["query"]
        return Program(events=tuple(evs), query=Query(q["entity"], q["prop"], q["time"]))


class _Applicability(StrEnum):
    TRUE = "T"
    FALSE = "F"
    INDET = "I"


class DeclarativeEngine:
    """Memoized recursive evaluator of the formal semantics above."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self._sets = [e for e in program.events if isinstance(e, SetEvent)]
        self._cancels: dict[str, list[int]] = {}
        for e in program.events:
            if isinstance(e, CancelEvent):
                self._cancels.setdefault(e.target, []).append(e.time)
        self.value_at = functools.cache(self._value_at)

    def _active(self, e: SetEvent, t: int, strict: bool) -> bool:
        if strict:
            if not e.time < t:
                return False
            if e.until is not None and not t <= e.until:
                return False
            return not any(tc < t for tc in self._cancels.get(e.id, ()))
        if not e.time <= t:
            return False
        if e.until is not None and not t < e.until:
            return False
        return not any(tc <= t for tc in self._cancels.get(e.id, ()))

    def _applicable(self, e: SetEvent) -> _Applicability:
        if e.condition is None:
            return _Applicability.TRUE
        v = self.value_at(e.condition.entity, e.condition.prop, e.time, True)
        if isinstance(v, Status):
            return _Applicability.INDET
        return _Applicability.TRUE if v == e.condition.value else _Applicability.FALSE

    def _value_at(self, entity: str, prop: str, t: int, strict: bool = False) -> Resolved:
        cands = [
            e for e in self._sets
            if e.entity == entity and e.prop == prop and self._active(e, t, strict)
        ]
        groups: dict[tuple[int, int], list[SetEvent]] = {}
        for e in cands:
            groups.setdefault((e.time, e.authority), []).append(e)
        for key in sorted(groups, reverse=True):
            members = [(e, self._applicable(e)) for e in groups[key]]
            members = [(e, a) for e, a in members if a is not _Applicability.FALSE]
            if not members:
                continue
            if any(a is _Applicability.INDET for _, a in members):
                return Status.INDETERMINATE
            values = {e.value for e, _ in members}
            return values.pop() if len(values) == 1 else Status.CONFLICT
        return Status.UNKNOWN

    def answer(self) -> Resolved:
        q = self.program.query
        return self.value_at(q.entity, q.prop, q.time, False)

    def trace(self) -> list[dict[str, Any]]:
        """Resolved state of every (entity, prop) key at each distinct event time <= t_q."""
        q = self.program.query
        keys = sorted({(e.entity, e.prop) for e in self._sets})
        times = sorted({e.time for e in self.program.events if e.time <= q.time} | {q.time})
        return [
            {"time": t, "state": {f"{u}.{k}": str(self.value_at(u, k, t, False)) for u, k in keys}}
            for t in times
        ]


def resolve(program: Program) -> Resolved:
    return DeclarativeEngine(program).answer()
