"""Independent operational reference implementation of APEX-T semantics.

This is written separately from ``state_machine.DeclarativeEngine``, which is recursive
and query-driven, and uses a different algorithm: a chronological sweep over all
change points that keeps an explicit active-assertion table. Agreement between the two
implementations on randomly generated programs (tests/data/test_differential.py) is the
evidence for label correctness. Neither implementation is trusted alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from apex.data.state_machine import CancelEvent, Program, Resolved, SetEvent, Status


@dataclass
class _Assertion:
    event: SetEvent
    indeterminate: bool


def _derive(active: dict[str, _Assertion], entity: str, prop: str) -> Resolved:
    rows = [a for a in active.values() if a.event.entity == entity and a.event.prop == prop]
    if not rows:
        return Status.UNKNOWN
    top = max((a.event.time, a.event.authority) for a in rows)
    winners = [a for a in rows if (a.event.time, a.event.authority) == top]
    if any(a.indeterminate for a in winners):
        return Status.INDETERMINATE
    vals = sorted({a.event.value for a in winners})
    return vals[0] if len(vals) == 1 else Status.CONFLICT


def replay(program: Program) -> Resolved:
    q = program.query
    sets = [e for e in program.events if isinstance(e, SetEvent)]
    cancels = [e for e in program.events if isinstance(e, CancelEvent)]

    points: set[int] = set()
    for s in sets:
        points.add(s.time)
        if s.until is not None:
            points.add(s.until)
    points.update(c.time for c in cancels)

    active: dict[str, _Assertion] = {}
    cancelled: set[str] = set()

    for tau in sorted(p for p in points if p <= q.time):
        snapshot = dict(active)  # state on the half-open interval just before tau

        # 1. expiries: an assertion with until == tau is no longer active at tau
        for eid in [eid for eid, a in active.items()
                    if a.event.until is not None and a.event.until <= tau]:
            del active[eid]
        # 2. cancellations effective at tau
        for c in cancels:
            if c.time == tau:
                cancelled.add(c.target)
                active.pop(c.target, None)
        # 3. new assertions effective at tau
        for s in sets:
            if s.time != tau or s.id in cancelled:
                continue
            if s.condition is None:
                active[s.id] = _Assertion(s, indeterminate=False)
                continue
            cv = _derive(snapshot, s.condition.entity, s.condition.prop)
            if isinstance(cv, Status):
                active[s.id] = _Assertion(s, indeterminate=True)
            elif cv == s.condition.value:
                active[s.id] = _Assertion(s, indeterminate=False)
            # else: condition false, so the event never applies

    return _derive(active, q.entity, q.prop)
