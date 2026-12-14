"""APEX-T abstract program generators (scenario families).

Each generator returns an abstract ``Program`` with no surface text, plus
generation-side information. Labels come only from the formal engines, never from the
generator's intent. The generator's *intended* answer is cross-checked against both
engines in ``apex.data.build``, which catches generator bugs.

Difficulty is controlled independently via ``GenParams``:
``depth`` (assertions on the queried key), ``distractors`` (events on other keys),
``entities`` (entity pool size) and ``dependency_depth`` (conditional chain length).
Context length is a function of these and is reported, not controlled directly.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from apex.data.state_machine import (
    CancelEvent,
    Condition,
    Event,
    Program,
    Query,
    SetEvent,
)

# ---------------------------------------------------------------------------- domain
ENTITY_KINDS: dict[str, tuple[str, ...]] = {
    "Order": ("location", "status", "carrier", "priority"),
    "Ticket": ("assignee", "priority", "status", "queue"),
    "Account": ("tier", "owner", "region", "status"),
    "Vessel": ("location", "berth", "status", "captain"),
}
VALUES: dict[str, tuple[str, ...]] = {
    "location": ("Pune", "Mumbai", "Bengaluru", "Chennai", "Delhi", "Kolkata", "Jaipur",
                 "Lisbon", "Oslo", "Lagos", "Quito", "Osaka", "Perth", "Tunis"),
    "status": ("pending", "packed", "shipped", "held", "delivered", "returned", "open",
               "closed", "suspended", "active", "archived", "escalated"),
    "carrier": ("Northwind", "BlueLine", "Kestrel", "Meridian", "Orbit", "Saffron"),
    "priority": ("low", "medium", "high", "urgent", "critical", "deferred"),
    "assignee": ("Asha", "Bruno", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana",
                 "Ivo", "Jun", "Kavya", "Lior"),
    "queue": ("billing", "returns", "onboarding", "security", "logistics", "refunds"),
    "tier": ("bronze", "silver", "gold", "platinum", "basic", "enterprise"),
    "owner": ("Mira", "Nikhil", "Olga", "Pavel", "Rhea", "Sami", "Tomas", "Uma"),
    "region": ("north", "south", "east", "west", "central", "coastal"),
    "berth": ("B1", "B2", "B3", "B4", "C7", "D9", "E2"),
    "captain": ("Ito", "Mendes", "Okafor", "Lindqvist", "Rao", "Varga"),
}
SOURCES: dict[str, int] = {  # source -> authority; also stated in the rules preamble
    "system of record": 3,
    "operations log": 2,
    "customer email": 1,
    "daily summary": 1,
}
DEFAULT_SOURCE = "operations log"
STEP = 5  # minutes; all times are multiples of STEP
HORIZON = 20 * 24 * 60


@dataclass(frozen=True)
class GenParams:
    depth: int = 4
    distractors: int = 4
    entities: int = 3
    dependency_depth: int = 1


@dataclass
class GenResult:
    program: Program
    family: str
    params: GenParams
    hard_negatives: list[str] = field(default_factory=list)
    intended: str | None = None  # generator's intended answer; None = "undetermined"


class _Builder:
    def __init__(self, rng: random.Random, params: GenParams) -> None:
        self.rng = rng
        self.params = params
        self.events: list[Event] = []
        self._refs: set[str] = set()
        kinds = rng.sample(sorted(ENTITY_KINDS), k=min(2, len(ENTITY_KINDS)))
        self.entities: list[tuple[str, str]] = []  # (name, kind)
        while len(self.entities) < max(1, params.entities):
            kind = rng.choice(kinds)
            name = f"{kind} {rng.randint(100, 9999)}"
            if name not in {e for e, _ in self.entities}:
                self.entities.append((name, kind))

    # ids are random-looking reference codes, so they carry no order information
    def ref(self) -> str:
        while True:
            r = f"U-{self.rng.randint(1000, 99999)}"
            if r not in self._refs:
                self._refs.add(r)
                return r

    def times(self, n: int, lo: int = STEP, hi: int = HORIZON - 2 * 24 * 60) -> list[int]:
        slots = self.rng.sample(range(lo // STEP, hi // STEP), k=n)
        return sorted(s * STEP for s in slots)

    def target(self) -> tuple[str, str]:
        ent, kind = self.entities[0]
        return ent, self.rng.choice(ENTITY_KINDS[kind])

    def values(self, prop: str, n: int, exclude: tuple[str, ...] = ()) -> list[str]:
        pool = [v for v in VALUES[prop] if v not in exclude]
        return [self.rng.choice(pool) for _ in range(n)]

    def distinct_values(self, prop: str, n: int) -> list[str]:
        return self.rng.sample(VALUES[prop], k=n)

    def set(self, ent: str, prop: str, val: str, t: int, *, source: str = DEFAULT_SOURCE,
            until: int | None = None, cond: Condition | None = None) -> SetEvent:
        e = SetEvent(id=self.ref(), entity=ent, prop=prop, value=val, time=t,
                     authority=SOURCES[source], until=until, condition=cond, source=source)
        self.events.append(e)
        return e

    def cancel(self, target: SetEvent, t: int, source: str = DEFAULT_SOURCE) -> CancelEvent:
        c = CancelEvent(id=self.ref(), target=target.id, time=t, source=source)
        self.events.append(c)
        return c

    def add_distractors(self, avoid: tuple[str, str],
                        also_avoid: frozenset[tuple[str, str]] = frozenset()) -> list[str]:
        """Events on other keys. Same-prop/other-entity distractors give hard negatives.

        ``also_avoid`` excludes keys whose values affect the answer (e.g. condition keys).
        """
        hard: list[str] = []
        keys = [(e, p) for e, k in self.entities for p in ENTITY_KINDS[k]
                if (e, p) != avoid and (e, p) not in also_avoid]
        for t in self.times(self.params.distractors) if self.params.distractors else []:
            ent, prop = self.rng.choice(keys)
            val = self.rng.choice(VALUES[prop])
            self.set(ent, prop, val, t)
            if prop == avoid[1]:
                hard.append(val)
        return hard

    def build(self, query: Query, *, shuffle: bool = False) -> Program:
        evs = list(self.events)
        if shuffle:
            self.rng.shuffle(evs)
        else:
            evs.sort(key=lambda e: e.time)  # ingestion follows effective time
        return Program(events=tuple(evs), query=query)


def _end(b: _Builder) -> int:
    return HORIZON - 24 * 60  # query "as of" after all events


def _changing_values(b: _Builder, prop: str, n: int) -> list[str]:
    """n values where consecutive values differ (so every overwrite is observable)."""
    out = [b.rng.choice(VALUES[prop])]
    while len(out) < n:
        out.append(b.rng.choice([v for v in VALUES[prop] if v != out[-1]]))
    return out


# --------------------------------------------------------------------------- families
def property_overwrite(rng: random.Random, p: GenParams, *, shuffle: bool = False) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    vals = _changing_values(b, prop, p.depth)
    for t, v in zip(b.times(p.depth), vals, strict=True):
        b.set(ent, prop, v, t)
    hard = b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, _end(b)), shuffle=shuffle), "property_overwrite",
                     p, hard, intended=vals[-1])


def out_of_order(rng: random.Random, p: GenParams) -> GenResult:
    r = property_overwrite(rng, p, shuffle=True)
    r.family = "out_of_order"
    return r


def multi_entity(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, GenParams(p.depth, p.distractors, max(2, p.entities), p.dependency_depth))
    ent, prop = b.target()
    others = [e for e, k in b.entities[1:] if prop in ENTITY_KINDS[k]] or [b.entities[1][0]]
    times = b.times(2 * p.depth)
    rng.shuffle(times)
    tgt_times, oth_times = sorted(times[: p.depth]), times[p.depth:]
    vals = _changing_values(b, prop, p.depth)
    for t, v in zip(tgt_times, vals, strict=True):
        b.set(ent, prop, v, t)
    hard = []
    for t in oth_times:  # interleaved updates to the same property of other entities
        v = rng.choice(VALUES[prop])
        b.set(rng.choice(others), prop, v, t)
        hard.append(v)
    hard += b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, _end(b))), "multi_entity", p, hard, vals[-1])


def stale_summary(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    times = b.times(p.depth)
    vals = _changing_values(b, prop, p.depth)
    for t, v in zip(times, vals, strict=True):
        b.set(ent, prop, v, t)
    stale = p.depth >= 2 and rng.random() < 0.75
    if stale:  # snapshot taken between two updates, ingested *last*
        i = rng.randrange(p.depth - 1)
        ts = rng.randrange(times[i] // STEP + 1, times[i + 1] // STEP) * STEP \
            if times[i + 1] - times[i] > STEP else times[i]
        snap = vals[i]
    else:
        ts, snap = times[-1] + STEP, vals[-1]
    hard = b.add_distractors((ent, prop))
    prog = b.build(Query(ent, prop, _end(b)))
    summ = SetEvent(id=b.ref(), entity=ent, prop=prop, value=snap, time=ts,
                    authority=SOURCES["daily summary"], source="daily summary")
    prog = Program(events=(*prog.events, summ), query=prog.query)
    return GenResult(prog, "stale_summary", p, hard, vals[-1])


def conditional_update(rng: random.Random, p: GenParams) -> GenResult:
    q = GenParams(p.depth, p.distractors, max(2, p.entities), 1)
    return _chain(rng, q, "conditional_update")


def dependent_updates(rng: random.Random, p: GenParams) -> GenResult:
    q = GenParams(p.depth, p.distractors, max(p.dependency_depth + 1, p.entities),
                  max(2, p.dependency_depth))
    return _chain(rng, q, "dependent_updates")


def _chain(rng: random.Random, p: GenParams, family: str) -> GenResult:
    """Chain C_0 -> C_1 -> ... -> target of length dependency_depth.

    C_0 is set unconditionally. Each next link is a conditional update that fires iff the
    previous key holds a specific value. With probability 1/2 one link is broken (the
    condition expects a different value), so the target keeps its base value.
    """
    b = _Builder(rng, p)
    ent, prop = b.target()
    k = p.dependency_depth
    base_depth = max(1, p.depth - 1)
    times = b.times(base_depth + k + 1)
    base_vals = _changing_values(b, prop, base_depth)
    for t, v in zip(times[:base_depth], base_vals, strict=True):
        b.set(ent, prop, v, t)
    chain_times = times[base_depth:]
    links: list[tuple[str, str]] = []
    for e, kind in b.entities[1:]:
        for pr in ENTITY_KINDS[kind]:
            links.append((e, pr))
    rng.shuffle(links)
    links = links[:k]
    while len(links) < k:  # not enough entities: reuse other props of the target entity
        pr = rng.choice([x for x in ENTITY_KINDS[b.entities[0][1]] if x != prop])
        links.append((ent, pr))
    broken = rng.randrange(k) if rng.random() < 0.5 else None
    prev_key, prev_val = links[0], rng.choice(VALUES[links[0][1]])
    b.set(*prev_key, prev_val, chain_times[0])
    holds = True
    for i, key in enumerate(links[1:], start=1):
        v = rng.choice(VALUES[key[1]])
        expect = prev_val if broken != i - 1 else rng.choice(
            [x for x in VALUES[prev_key[1]] if x != prev_val])
        holds = holds and expect == prev_val
        b.set(*key, v, chain_times[i], cond=Condition(prev_key[0], prev_key[1], expect))
        if not holds:
            # downstream conditions reference a key that never received v. Make each
            # downstream key pre-set to a non-matching value so the outcome is a concrete
            # False rather than UNKNOWN.
            other = rng.choice([x for x in VALUES[key[1]] if x != v])
            b.set(*key, other, rng.randrange(0, chain_times[0] // STEP) * STEP)
        prev_key, prev_val = key, v
    new_val = rng.choice([x for x in VALUES[prop] if x != base_vals[-1]])
    expect = prev_val if broken != k - 1 else rng.choice(
        [x for x in VALUES[prev_key[1]] if x != prev_val])
    holds = holds and expect == prev_val
    b.set(ent, prop, new_val, chain_times[k], cond=Condition(prev_key[0], prev_key[1], expect))
    hard = [new_val] if not holds else [base_vals[-1]]
    hard += b.add_distractors((ent, prop), also_avoid=frozenset(links))
    intended = new_val if holds else base_vals[-1]
    return GenResult(b.build(Query(ent, prop, _end(b))), family, p, hard, intended)


def cancellation(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    d = max(2, p.depth)
    times = b.times(d + 1)
    vals = _changing_values(b, prop, d)
    sets = [b.set(ent, prop, v, t) for t, v in zip(times[:d], vals, strict=True)]
    # cancel the latest update (reverts to the previous one) or, half the time, an
    # earlier one (no effect on the current value)
    idx = d - 1 if rng.random() < 0.5 else rng.randrange(d - 1)
    b.cancel(sets[idx], times[d])
    alive = [v for i, v in enumerate(vals) if i != idx]
    hard = [vals[idx], *b.add_distractors((ent, prop))]
    return GenResult(b.build(Query(ent, prop, _end(b))), "cancellation", p, hard, alive[-1])


def temporary_expiry(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    base_n = max(1, p.depth - 1)
    times = b.times(base_n + 2)
    vals = _changing_values(b, prop, base_n + 1)
    for t, v in zip(times[:base_n], vals[:base_n], strict=True):
        b.set(ent, prop, v, t)
    t0, until = times[base_n], times[base_n + 1]
    b.set(ent, prop, vals[-1], t0, until=until)
    during = rng.random() < 0.5
    qt = rng.randrange(t0 // STEP, until // STEP) * STEP if during else _end(b)
    hard = b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, qt)), "temporary_expiry", p, hard,
                     vals[-1] if during else vals[base_n - 1])


def conflicting_observations(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    base_n = max(1, p.depth - 2)
    times = b.times(base_n + 1)
    vals = _changing_values(b, prop, base_n)
    for t, v in zip(times[:base_n], vals, strict=True):
        b.set(ent, prop, v, t)
    a, c = b.distinct_values(prop, 2)
    tie = rng.random() < 0.5
    if tie:  # same time, same authority -> undeterminable
        src = rng.choice(["operations log", "customer email"])
        b.set(ent, prop, a, times[-1], source=src)
        b.set(ent, prop, c, times[-1], source=src)
        intended = None
    else:  # same time, different authority -> higher authority wins
        b.set(ent, prop, a, times[-1], source="system of record")
        b.set(ent, prop, c, times[-1], source="customer email")
        intended = a
    hard = [a, c, *b.add_distractors((ent, prop))]
    return GenResult(b.build(Query(ent, prop, _end(b)), shuffle=rng.random() < 0.5),
                     "conflicting_observations", p, hard, intended)


def missing_information(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, GenParams(p.depth, max(p.distractors, 2), max(2, p.entities), 1))
    ent, prop = b.target()
    present = rng.random() < 0.5
    vals = _changing_values(b, prop, p.depth)
    times = b.times(p.depth)
    hard: list[str] = []
    if present:
        for t, v in zip(times, vals, strict=True):
            b.set(ent, prop, v, t)
    else:  # the same property is set for *other* entities only
        others = [e for e, k in b.entities[1:] if prop in ENTITY_KINDS[k]] or \
            [e for e, _ in b.entities[1:]]
        for t, v in zip(times, vals, strict=True):
            b.set(rng.choice(others), prop, v, t)
        hard += vals
    hard += b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, _end(b))), "missing_information", p, hard,
                     vals[-1] if present else None)


def cross_document(rng: random.Random, p: GenParams) -> GenResult:
    """Updates spread over sources of different authority, ingested as separate documents.

    The latest update is contradicted at the *same* effective time by a lower-authority
    source when one exists, so the answer requires the authority rule.
    """
    b = _Builder(rng, p)
    ent, prop = b.target()
    srcs = ["system of record", "operations log", "customer email"]
    d = max(2, p.depth)
    vals = _changing_values(b, prop, d)
    last = None
    for t, v in zip(b.times(d), vals, strict=True):
        last = b.set(ent, prop, v, t, source=rng.choice(srcs))
    assert last is not None
    hard: list[str] = []
    lower = [s for s in srcs if SOURCES[s] < last.authority]
    if lower:
        contra = rng.choice([v for v in VALUES[prop] if v != vals[-1]])
        b.set(ent, prop, contra, last.time, source=rng.choice(lower))
        hard.append(contra)
    hard += b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, _end(b)), shuffle=True), "cross_document", p,
                     hard, vals[-1])


def point_in_time(rng: random.Random, p: GenParams) -> GenResult:
    b = _Builder(rng, p)
    ent, prop = b.target()
    times = b.times(p.depth)
    vals = _changing_values(b, prop, p.depth)
    for t, v in zip(times, vals, strict=True):
        b.set(ent, prop, v, t)
    j = rng.randrange(-1 if rng.random() < 0.15 else 0, p.depth)  # -1 = before any update
    if j == -1:
        qt, intended = rng.randrange(0, times[0] // STEP) * STEP, None
    else:
        hi = times[j + 1] if j + 1 < p.depth else _end(b)
        qt, intended = rng.randrange(times[j] // STEP, hi // STEP) * STEP, vals[j]
    hard = [v for v in vals if v != intended] + b.add_distractors((ent, prop))
    return GenResult(b.build(Query(ent, prop, qt)), "point_in_time", p, hard, intended)


def distractor_heavy(rng: random.Random, p: GenParams) -> GenResult:
    q = GenParams(p.depth, max(16, 4 * p.distractors), max(4, p.entities), 1)
    r = property_overwrite(rng, q, shuffle=rng.random() < 0.5)
    r.family, r.params = "distractor_heavy", q
    return r


FAMILIES: dict[str, Callable[[random.Random, GenParams], GenResult]] = {
    "property_overwrite": property_overwrite,
    "multi_entity": multi_entity,
    "out_of_order": out_of_order,
    "stale_summary": stale_summary,
    "conditional_update": conditional_update,
    "dependent_updates": dependent_updates,
    "cancellation": cancellation,
    "temporary_expiry": temporary_expiry,
    "conflicting_observations": conflicting_observations,
    "missing_information": missing_information,
    "cross_document": cross_document,
    "point_in_time": point_in_time,
    "distractor_heavy": distractor_heavy,
}

# Specified in research/apex-t-specification.md but NOT implemented in Milestone 1:
NOT_IMPLEMENTED = ("entity_identity_ambiguity", "concurrent_partial_order")
