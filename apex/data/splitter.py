"""Structural fingerprints and group-isolated split assignment.

``structure_hash`` identifies a program up to (i) consistent renaming of entities,
properties, values, sources and event ids, and (ii) strictly monotone re-timing.
Two examples with equal structure hashes are the same reasoning problem in different
words. They must never be split across train and evaluation.

Splits are assigned per *structure group* by keyed hashing, never per row:
bucket = SHA-256(salt || structure_hash) mod 1000.
"""

from __future__ import annotations

import hashlib
from typing import Any

from apex.data.state_machine import CancelEvent, Program, SetEvent
from apex.schemas.decision import Split
from apex.utils.hashing import sha256_obj

DEFAULT_SALT = "apex-t-split-v1"
# cumulative per-mille boundaries for in-distribution splits
IN_DIST_BOUNDARIES: tuple[tuple[Split, int], ...] = (
    (Split.TRAIN, 600),
    (Split.DEVELOPMENT, 700),
    (Split.CALIBRATION, 800),
    (Split.TEST, 1000),
)


def program_hash(program: Program) -> str:
    return sha256_obj(program.to_dict())


def structure_signature(program: Program) -> dict[str, Any]:
    times = sorted({e.time for e in program.events}
                   | {e.until for e in program.events if isinstance(e, SetEvent) and e.until}
                   | {program.query.time})
    rank = {t: i for i, t in enumerate(times)}
    names: dict[tuple[str, str], str] = {}

    def canon(kind: str, x: str) -> str:
        key = (kind, x)
        if key not in names:
            names[key] = f"{kind}{sum(1 for k in names if k[0] == kind)}"
        return names[key]

    q = program.query
    canon("E", q.entity)
    canon("P", q.prop)
    # deterministic canonical order that does not depend on surface names or ids
    def sort_key(e: SetEvent | CancelEvent) -> tuple[Any, ...]:
        if isinstance(e, SetEvent):
            return (rank[e.time], 0, -e.authority, e.until is not None, e.condition is not None)
        return (rank[e.time], 1, 0, False, False)

    evs = sorted(program.events, key=sort_key)
    idmap = {e.id: f"x{i}" for i, e in enumerate(evs)}
    out = []
    for e in evs:
        if isinstance(e, SetEvent):
            c = e.condition
            out.append([
                "S", idmap[e.id], canon("E", e.entity), canon("P", e.prop), canon("V", e.value),
                rank[e.time], e.authority, None if e.until is None else rank[e.until],
                None if c is None else [canon("E", c.entity), canon("P", c.prop),
                                        canon("V", c.value)],
            ])
        else:
            out.append(["C", idmap[e.id], idmap[e.target], rank[e.time]])
    return {"events": out, "query": [canon("E", q.entity), canon("P", q.prop), rank[q.time]]}


def structure_hash(program: Program) -> str:
    return sha256_obj(structure_signature(program))


def bucket(structure: str, salt: str = DEFAULT_SALT) -> int:
    h = hashlib.sha256((salt + "|" + structure).encode()).digest()
    return int.from_bytes(h[:8], "big") % 1000


def assign_split(structure: str, salt: str = DEFAULT_SALT) -> Split:
    b = bucket(structure, salt)
    for split, upper in IN_DIST_BOUNDARIES:
        if b < upper:
            return split
    raise AssertionError("unreachable")
