"""Hypothesis strategies for random APEX-T programs."""

from __future__ import annotations

from hypothesis import strategies as st

from apex.data.state_machine import CancelEvent, Condition, Event, Program, Query, SetEvent

ENT = ["A", "B"]
PROP = ["p", "q"]
VAL = ["x", "y", "z"]


@st.composite
def programs(draw: st.DrawFn, max_events: int = 10) -> Program:
    n = draw(st.integers(1, max_events))
    events: list[Event] = []
    set_ids: list[str] = []
    for i in range(n):
        if set_ids and draw(st.integers(0, 5)) == 0:
            events.append(CancelEvent(id=f"c{i}", target=draw(st.sampled_from(set_ids)),
                                      time=draw(st.integers(0, 12))))
            continue
        t = draw(st.integers(0, 10))
        until = draw(st.one_of(st.none(), st.integers(t + 1, t + 6)))
        cond = draw(st.one_of(st.none(), st.builds(
            Condition, st.sampled_from(ENT), st.sampled_from(PROP), st.sampled_from(VAL))))
        events.append(SetEvent(
            id=f"s{i}", entity=draw(st.sampled_from(ENT)), prop=draw(st.sampled_from(PROP)),
            value=draw(st.sampled_from(VAL)), time=t, authority=draw(st.integers(1, 2)),
            until=until, condition=cond))
        set_ids.append(f"s{i}")
    q = Query(draw(st.sampled_from(ENT)), draw(st.sampled_from(PROP)), draw(st.integers(0, 14)))
    return Program(events=tuple(events), query=q)
