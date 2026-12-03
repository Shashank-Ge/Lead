from __future__ import annotations

import random
from collections import Counter

from hypothesis import given, settings
from hypothesis import strategies as st

from apex.baselines.symbolic import parse_request
from apex.data.build import PoolConfig, generate_pool
from apex.data.event_generator import FAMILIES, GenParams
from apex.data.reference_replay import replay
from apex.data.renderers import UNDETERMINED_TEXT
from apex.data.splitter import structure_hash
from apex.data.state_machine import Program, SetEvent, Status, resolve
from apex.data.validation import check_request_isolation, check_split_isolation, validate
from apex.schemas.dataset import fingerprint
from apex.schemas.decision import DecisionExample


def test_generation_is_deterministic(small_pool: list[DecisionExample]) -> None:
    pool = PoolConfig(name="t", seed="test-seed", per_family=25, depths=(1, 2, 4, 8),
                      distractors=(0, 2, 4), entities=(2, 3), dependency_depths=(1, 2, 3),
                      template_set="A", families=tuple(FAMILIES))
    assert fingerprint(generate_pool(pool)) == fingerprint(small_pool)


def test_every_family_generates_and_labels_agree() -> None:
    for fam, fn in FAMILIES.items():
        for i in range(30):
            r = fn(random.Random(f"{fam}{i}"), GenParams(depth=4, distractors=3))
            assert resolve(r.program) == replay(r.program), fam


def test_options_well_formed(small_pool: list[DecisionExample]) -> None:
    for ex in small_pool:
        texts = [o.text for o in ex.input.options]
        assert len(texts) == 5 and len(set(texts)) == 5
        assert texts.count(UNDETERMINED_TEXT) == 1  # always present: no presence shortcut
        gold = next(o.text for o in ex.input.options if o.id == ex.target.correct_option_ids[0])
        assert (gold == UNDETERMINED_TEXT) == (not ex.target.answerable)


def test_rendered_text_round_trips_to_same_answer(small_pool: list[DecisionExample]) -> None:
    """Metamorphic/semantic check: text -> parse -> solve == gold program -> solve."""
    for ex in small_pool:
        parsed = parse_request(ex.to_request())
        gold = Program.from_dict(ex.metadata.annotation["program"])
        assert replay(parsed) == replay(gold), ex.example_id


def test_split_and_request_isolation(small_pool: list[DecisionExample]) -> None:
    by = {}
    for ex in small_pool:
        by.setdefault(ex.metadata.split.value, []).append(ex)
    assert check_split_isolation(by) == []
    assert check_request_isolation(small_pool) == []
    assert validate(by)["ok"]


def test_structure_hash_invariant_to_renaming_and_retiming(
    small_pool: list[DecisionExample],
) -> None:
    for ex in small_pool[:60]:
        p = Program.from_dict(ex.metadata.annotation["program"])
        ren: dict[str, str] = {}

        def rn(x: str, ren: dict[str, str] = ren) -> str:
            return ren.setdefault(x, f"Z{len(ren)}")
        evs = []
        for e in p.events:
            if isinstance(e, SetEvent):
                c = e.condition
                evs.append(SetEvent(id="r" + e.id, entity=rn(e.entity), prop=rn("p" + e.prop),
                                    value=rn("v" + e.value), time=3 * e.time + 7,
                                    authority=e.authority,
                                    until=None if e.until is None else 3 * e.until + 7,
                                    condition=None if c is None else type(c)(
                                        rn(c.entity), rn("p" + c.prop), rn("v" + c.value)),
                                    source=e.source))
            else:
                evs.append(type(e)(id="r" + e.id, target="r" + e.target, time=3 * e.time + 7,
                                   source=e.source))
        q = type(p.query)(rn(p.query.entity), rn("p" + p.query.prop), 3 * p.query.time + 7)
        p2 = Program(events=tuple(evs), query=q)
        assert structure_hash(p2) == structure_hash(p)
        assert resolve(p2) is not None


def test_option_permutation_preserves_gold(small_pool: list[DecisionExample]) -> None:
    """Option-permutation: reordering options must not change the oracle answer text."""
    rng = random.Random(0)
    for ex in small_pool[:100]:
        req = ex.to_request()
        opts = list(req.input.options)
        rng.shuffle(opts)
        new_input = req.input.model_copy(update={"options": tuple(opts)})
        perm = req.model_copy(update={"input": new_input})
        gold = ex.target.correct_option_ids[0]
        gold_text = next(o.text for o in ex.input.options if o.id == gold)
        parsed = replay(parse_request(perm))
        assert (gold_text == UNDETERMINED_TEXT) == isinstance(parsed, Status)
        if not isinstance(parsed, Status):
            assert parsed == gold_text


def test_answer_positions_roughly_uniform(small_pool: list[DecisionExample]) -> None:
    c = Counter(ex.input.option_ids.index(ex.target.correct_option_ids[0]) for ex in small_pool)
    assert min(c.values()) > 0.1 * len(small_pool)


@settings(max_examples=60, deadline=None)
@given(st.sampled_from(sorted(FAMILIES)), st.integers(0, 10_000),
       st.sampled_from([1, 2, 4, 8, 16]), st.sampled_from([0, 4, 16]))
def test_generators_property(fam: str, seed: int, depth: int, distractors: int) -> None:
    r = FAMILIES[fam](random.Random(seed), GenParams(depth=depth, distractors=distractors,
                                                     entities=3, dependency_depth=3))
    ans = resolve(r.program)
    assert ans == replay(r.program)
    assert (None if isinstance(ans, Status) else ans) == r.intended
