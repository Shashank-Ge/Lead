"""Answer-space construction for APEX-T questions.

Every question has K = 5 options: four candidate values and the fixed
"cannot be determined" option. The undetermined option is present in *every* question,
even when the answer is determinable, so its presence carries no label information.
Option positions are shuffled with a seeded RNG, and position balance is audited in
``apex.data.validation``.

Distractor values are chosen adversarially in this order:
(1) other values the queried key took in the history,
(2) hard negatives from the generator (same property on other entities, cancelled
    values, stale snapshot values, ...),
(3) random domain values.
A system therefore cannot win by picking "the value that is mentioned".
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from apex.data.event_generator import VALUES, GenResult
from apex.data.renderers import UNDETERMINED_TEXT
from apex.data.state_machine import Resolved, SetEvent, Status

K_VALUES = 4
OPTION_IDS = ("a", "b", "c", "d", "e")
UNDETERMINED_KEY = "__undetermined__"


@dataclass(frozen=True)
class AnswerSpace:
    options: tuple[tuple[str, str], ...]  # (option id, text)
    correct_id: str
    value_of: dict[str, str]  # option id -> value or UNDETERMINED_KEY


def build_answer_space(gen: GenResult, answer: Resolved, rng: random.Random) -> AnswerSpace:
    q = gen.program.query
    correct_value = None if isinstance(answer, Status) else answer
    history = [e.value for e in gen.program.events
               if isinstance(e, SetEvent) and e.entity == q.entity and e.prop == q.prop]
    chosen: list[str] = [] if correct_value is None else [correct_value]
    for pool in (history, gen.hard_negatives, list(VALUES[q.prop])):
        cands = [v for v in dict.fromkeys(pool) if v not in chosen]
        rng.shuffle(cands)
        for v in cands:
            if len(chosen) >= K_VALUES:
                break
            chosen.append(v)
    assert len(chosen) == K_VALUES, "value vocabulary too small"
    keys = [*chosen, UNDETERMINED_KEY]
    rng.shuffle(keys)
    value_of = dict(zip(OPTION_IDS, keys, strict=True))
    options = tuple((oid, UNDETERMINED_TEXT if v == UNDETERMINED_KEY else v)
                    for oid, v in value_of.items())
    want = UNDETERMINED_KEY if correct_value is None else correct_value
    correct_id = next(oid for oid, v in value_of.items() if v == want)
    return AnswerSpace(options, correct_id, value_of)
