from __future__ import annotations

from apex.data.contamination import audit, near_duplicate_pairs, normalized_hash
from apex.schemas.decision import DecisionExample


def test_near_duplicates_detected() -> None:
    base = " ".join(f"w{i}" for i in range(200))
    mod = base.replace("w50 ", "zz ")
    other = " ".join(f"t{i}" for i in range(200))
    pairs = near_duplicate_pairs([base, mod, other], threshold=0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_normalized_hash_ignores_digits(small_pool: list[DecisionExample]) -> None:
    ex = small_pool[0]
    pre, body = ex.input.state.split("\n\n", 1)  # renumber records only, not the preamble
    renum = ex.model_copy(update={"input": ex.input.model_copy(update={
        "state": pre + "\n\n" + body.replace("1", "7")})})
    assert normalized_hash(ex) == normalized_hash(renum)


def test_audit_detects_planted_leak(small_pool: list[DecisionExample]) -> None:
    a, b = small_pool[:50], small_pool[50:100]
    leaked = [*b, a[0]]
    rep = audit({"train": a, "development": leaked}, near_sample=200)
    pair = rep["pairs"]["development~train"]
    assert pair["exact"] == 1 and pair["structure"] >= 1
