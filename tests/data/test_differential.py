"""Differential test: declarative engine == operational replay on random programs."""

from __future__ import annotations

import random

from hypothesis import given, settings

from apex.data.reference_replay import replay
from apex.data.state_machine import Program, resolve
from tests.data.strategies import programs


@settings(max_examples=3000, deadline=None)
@given(programs())
def test_engines_agree(p: Program) -> None:
    assert resolve(p) == replay(p)


@settings(max_examples=500, deadline=None)
@given(programs())
def test_ingestion_order_is_semantically_irrelevant(p: Program) -> None:
    evs = list(p.events)
    random.Random(len(evs)).shuffle(evs)
    shuffled = Program(events=tuple(evs), query=p.query)
    assert resolve(shuffled) == resolve(p)
    assert replay(shuffled) == replay(p)
