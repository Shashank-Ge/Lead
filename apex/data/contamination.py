"""Cross-split contamination audit.

Detectors, from strictest to loosest:

1. exact:      SHA-256 of the model-visible request (state + question + options).
2. normalized: SHA-256 of the lower-cased, whitespace- and digit-normalized state+question.
   Digits are masked, so re-numbered entities and re-timed copies collide.
3. near:       MinHash (128 permutations, word 5-shingles, rules preamble removed) with
               Jaccard >= threshold, checked via LSH banding and then verified exactly.
               False negatives are possible: LSH recall is below 1 near the threshold.
               False positives are removed by exact Jaccard verification.
4. structure:  equal ``structure_hash`` (same reasoning problem up to renaming/re-timing).
5. skeleton:   equal structure restricted to events on the queried key, ignoring
               distractors. This is coarse by design. Overlap is *expected* for shallow
               programs and is reported, not treated as leakage.

The audit covers only leakage *within this project's data*. It cannot detect upstream
pretraining contamination of third-party models.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from apex.data.renderers import RULES_PREAMBLE
from apex.data.splitter import structure_signature
from apex.data.state_machine import Program
from apex.schemas.decision import DecisionExample
from apex.utils.hashing import sha256_obj, sha256_text

_WS = re.compile(r"\s+")
_DIGIT = re.compile(r"\d")
_PRIME32 = 4294967291  # largest prime < 2**32; a*x+b fits in uint64


def visible_text(ex: DecisionExample) -> str:
    st = ex.input.state.replace(RULES_PREAMBLE, "")
    opts = " | ".join(o.text for o in ex.input.options)
    return f"{st}\nQ: {ex.input.question}\nO: {opts}"


def exact_hash(ex: DecisionExample) -> str:
    return sha256_obj(ex.input.model_dump(mode="json"))


def normalized_hash(ex: DecisionExample) -> str:
    t = _DIGIT.sub("0", _WS.sub(" ", visible_text(ex).lower())).strip()
    return sha256_text(t)


def skeleton_hash(ex: DecisionExample) -> str | None:
    ann = ex.metadata.annotation or {}
    if "program" not in ann:
        return None
    sig = structure_signature(Program.from_dict(ann["program"]))
    q = sig["query"]
    key_events = [e for e in sig["events"] if e[0] == "C" or (e[2] == q[0] and e[3] == q[1])]
    return sha256_obj({"events": [e[:1] + e[2:] for e in key_events], "query": q[:2]})


class MinHasher:
    def __init__(self, num_perm: int = 128, shingle: int = 5, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME32, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME32, size=num_perm, dtype=np.uint64)
        self.k = shingle
        self.num_perm = num_perm

    def shingles(self, text: str) -> set[int]:
        w = _WS.sub(" ", text.lower()).split()
        if len(w) < self.k:
            w = w + [""] * (self.k - len(w))
        return {
            int.from_bytes(hashlib.blake2b(" ".join(w[i:i + self.k]).encode(),
                                           digest_size=4).digest(), "big")
            for i in range(len(w) - self.k + 1)
        }

    def signature(self, sh: set[int]) -> np.ndarray:
        x = np.fromiter(sh, dtype=np.uint64)  # 32-bit shingle hashes
        ax = (self.a[:, None] * x[None, :] + self.b[:, None]) % np.uint64(_PRIME32)
        return np.asarray(ax.min(axis=1), dtype=np.uint64)


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def near_duplicate_pairs(
    texts: Sequence[str], threshold: float = 0.8, bands: int = 16, num_perm: int = 128
) -> list[tuple[int, int, float]]:
    mh = MinHasher(num_perm=num_perm)
    shs = [mh.shingles(t) for t in texts]
    sigs = [mh.signature(s) for s in shs]
    rows = num_perm // bands
    cand: set[tuple[int, int]] = set()
    for b in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i, s in enumerate(sigs):
            buckets[s[b * rows:(b + 1) * rows].tobytes()].append(i)
        for ids in buckets.values():
            if 1 < len(ids) <= 500:
                cand.update(combinations(ids, 2))
    out = []
    for i, j in cand:
        jac = jaccard(shs[i], shs[j])
        if jac >= threshold:
            out.append((i, j, jac))
    return sorted(out)


def audit(splits: dict[str, list[DecisionExample]], near_threshold: float = 0.8,
          near_sample: int = 1500) -> dict[str, Any]:
    """Pairwise cross-split overlap counts per detector. Labels are never inspected."""
    detectors = {
        "exact": exact_hash,
        "normalized": normalized_hash,
        "structure": lambda e: e.metadata.structure_hash,
        "program": lambda e: e.metadata.program_hash,
        "skeleton": skeleton_hash,
    }
    report: dict[str, Any] = {"splits": {k: len(v) for k, v in splits.items()}, "pairs": {}}
    index = {name: {s: {fn(e) for e in exs} - {None} for s, exs in splits.items()}
             for name, fn in detectors.items()}
    names = sorted(splits)
    for a, b in combinations(names, 2):
        pair: dict[str, Any] = {}
        for det in detectors:
            pair[det] = len(index[det][a] & index[det][b])
        pair["near_duplicates"] = _near_cross(splits[a], splits[b], near_threshold, near_sample)
        report["pairs"][f"{a}~{b}"] = pair
    return report


def _near_cross(xa: list[DecisionExample], xb: list[DecisionExample], thr: float,
                sample: int) -> dict[str, Any]:
    sa, sb = xa[:sample], xb[:sample]
    # digits masked so re-numbered / re-timed copies of the same template text collide
    texts = [_DIGIT.sub("0", visible_text(e)) for e in (*sa, *sb)]
    pairs = [(i, j, s) for i, j, s in near_duplicate_pairs(texts, thr)
             if (i < len(sa)) != (j < len(sa))]
    return {"threshold": thr, "sampled": [len(sa), len(sb)], "cross_pairs": len(pairs),
            "max_jaccard": max((s for *_, s in pairs), default=None)}


def flatten(xs: Iterable[Iterable[DecisionExample]]) -> list[DecisionExample]:
    return [e for x in xs for e in x]
