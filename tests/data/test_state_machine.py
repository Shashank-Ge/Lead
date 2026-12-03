"""Hand-specified semantic cases. Each is checked on both engines."""

from __future__ import annotations

import pytest

from apex.data.reference_replay import replay
from apex.data.state_machine import (
    CancelEvent,
    Condition,
    Program,
    Query,
    SetEvent,
    Status,
    resolve,
)
from tests.data.strategies import programs

# NOTE: Status is a StrEnum, so always test isinstance(x, Status) before treating x as a value.


def both(events: list, q: Query) -> object:
    p = Program(events=tuple(events), query=q)
    a, b = resolve(p), replay(p)
    assert a == b
    return a


Q = Query("A", "p", 100)


def test_overwrite_latest_effective_time_wins() -> None:
    assert both([SetEvent("1", "A", "p", "x", 1), SetEvent("2", "A", "p", "y", 5)], Q) == "y"


def test_ingestion_order_ignored_out_of_order() -> None:
    assert both([SetEvent("2", "A", "p", "y", 5), SetEvent("1", "A", "p", "x", 1)], Q) == "y"


def test_missing_is_unknown() -> None:
    assert both([SetEvent("1", "B", "p", "x", 1)], Q) is Status.UNKNOWN


def test_point_in_time_query() -> None:
    evs = [SetEvent("1", "A", "p", "x", 1), SetEvent("2", "A", "p", "y", 5)]
    assert both(evs, Query("A", "p", 4)) == "x"
    assert both(evs, Query("A", "p", 5)) == "y"
    assert both(evs, Query("A", "p", 0)) is Status.UNKNOWN


def test_cancellation_reverts_and_is_not_retroactive() -> None:
    evs = [SetEvent("1", "A", "p", "x", 1), SetEvent("2", "A", "p", "y", 5),
           CancelEvent("c", "2", 8)]
    assert both(evs, Query("A", "p", 7)) == "y"
    assert both(evs, Query("A", "p", 8)) == "x"


def test_temporary_state_expires_half_open() -> None:
    evs = [SetEvent("1", "A", "p", "x", 1), SetEvent("2", "A", "p", "y", 5, until=9)]
    assert both(evs, Query("A", "p", 8)) == "y"
    assert both(evs, Query("A", "p", 9)) == "x"


def test_equal_precedence_conflict() -> None:
    evs = [SetEvent("1", "A", "p", "x", 5), SetEvent("2", "A", "p", "y", 5)]
    assert both(evs, Q) is Status.CONFLICT


def test_equal_precedence_agreement_is_not_conflict() -> None:
    evs = [SetEvent("1", "A", "p", "x", 5), SetEvent("2", "A", "p", "x", 5)]
    assert both(evs, Q) == "x"


def test_authority_breaks_time_ties_only() -> None:
    evs = [SetEvent("1", "A", "p", "x", 5, authority=3), SetEvent("2", "A", "p", "y", 5)]
    assert both(evs, Q) == "x"
    later_low = [SetEvent("1", "A", "p", "x", 5, authority=3), SetEvent("2", "A", "p", "y", 6)]
    assert both(later_low, Q) == "y"


@pytest.mark.parametrize(("cond_val", "expected"), [("on", "y"), ("off", "x")])
def test_conditional_update(cond_val: str, expected: str) -> None:
    evs = [SetEvent("0", "B", "q", "on", 1), SetEvent("1", "A", "p", "x", 1),
           SetEvent("2", "A", "p", "y", 5, condition=Condition("B", "q", cond_val))]
    assert both(evs, Q) == expected


def test_condition_evaluated_strictly_before_effective_time() -> None:
    # B.q flips to "on" at exactly t=5; the condition at t=5 sees the prior value "off".
    evs = [SetEvent("0", "B", "q", "off", 1), SetEvent("0b", "B", "q", "on", 5),
           SetEvent("1", "A", "p", "x", 1),
           SetEvent("2", "A", "p", "y", 5, condition=Condition("B", "q", "on"))]
    assert both(evs, Q) == "x"


def test_condition_on_unknown_is_indeterminate() -> None:
    evs = [SetEvent("1", "A", "p", "x", 1),
           SetEvent("2", "A", "p", "y", 5, condition=Condition("B", "q", "on"))]
    assert both(evs, Q) is Status.INDETERMINATE


def test_dependent_chain() -> None:
    evs = [SetEvent("a", "C", "r", "go", 1),
           SetEvent("b", "B", "q", "on", 3, condition=Condition("C", "r", "go")),
           SetEvent("c", "A", "p", "y", 5, condition=Condition("B", "q", "on"))]
    assert both(evs, Q) == "y"
    evs2 = [*evs, CancelEvent("k", "a", 2)]
    assert both(evs2, Q) is Status.INDETERMINATE  # C.r unknown at t=3 -> B.q indeterminate


def test_invalid_until_rejected() -> None:
    with pytest.raises(ValueError):
        SetEvent("1", "A", "p", "x", 5, until=5)


def test_cancel_unknown_target_rejected() -> None:
    with pytest.raises(ValueError):
        Program(events=(CancelEvent("c", "nope", 1),), query=Q)


def test_outcome_coverage() -> None:
    """Guard against a vacuous differential test: random programs must hit every outcome."""
    from hypothesis import find

    for target in (Status.UNKNOWN, Status.CONFLICT, Status.INDETERMINATE):
        find(programs(), lambda p, t=target: resolve(p) is t)
    find(programs(), lambda p: isinstance(resolve(p), str) and not isinstance(resolve(p), Status))
