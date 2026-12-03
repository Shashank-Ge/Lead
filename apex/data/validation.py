"""Dataset quality validation for APEX-T (and any DecisionExample dataset)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy import stats

from apex.schemas.decision import DecisionExample

FORBIDDEN_REQUEST_KEYS = {"target", "metadata", "correct_option_ids", "distribution",
                          "scenario_family", "program_hash", "structure_hash", "split"}


def _walk_keys(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _walk_keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _walk_keys(v)}
    return set()


def check_request_isolation(examples: list[DecisionExample]) -> list[str]:
    errs = []
    for ex in examples:
        req = ex.to_request().model_dump(mode="json")
        leaked = _walk_keys(req) & FORBIDDEN_REQUEST_KEYS
        if leaked:
            errs.append(f"{ex.example_id}: request exposes {sorted(leaked)}")
        if ex.example_id in str(req):
            errs.append(f"{ex.example_id}: request exposes example_id")
    return errs


def check_split_isolation(splits: dict[str, list[DecisionExample]]) -> list[str]:
    owner: dict[str, str] = {}
    errs = []
    for name, exs in splits.items():
        for ex in exs:
            h = ex.metadata.structure_hash
            if owner.setdefault(h, name) != name:
                errs.append(f"structure {h[:12]} in both {owner[h]} and {name}")
    return errs


def answer_position_test(examples: list[DecisionExample]) -> dict[str, Any]:
    """Chi-square goodness-of-fit of gold option position against uniform."""
    pos: Counter[int] = Counter()
    for ex in examples:
        ids = ex.input.option_ids
        pos[ids.index(ex.target.correct_option_ids[0])] += 1
    k = max(len(ex.input.options) for ex in examples)
    obs = np.array([pos.get(i, 0) for i in range(k)], dtype=float)
    chi2, p = stats.chisquare(obs)
    return {"counts": obs.astype(int).tolist(), "chi2": float(chi2), "p_value": float(p)}


def summarize(examples: list[DecisionExample]) -> dict[str, Any]:
    fam = Counter(ex.metadata.scenario_family for ex in examples)
    und: dict[str, list[int]] = defaultdict(list)
    diff: dict[str, list[float]] = defaultdict(list)
    for ex in examples:
        und[ex.metadata.scenario_family].append(int(not ex.target.answerable))
        for k, v in ex.metadata.difficulty.items():
            diff[k].append(float(v))
    return {
        "n": len(examples),
        "families": dict(sorted(fam.items())),
        "undetermined_rate_overall": float(np.mean([not e.target.answerable for e in examples]))
        if examples else None,
        "undetermined_rate_by_family": {k: round(float(np.mean(v)), 4)
                                        for k, v in sorted(und.items())},
        "difficulty": {k: {"min": min(v), "median": float(np.median(v)), "max": max(v)}
                       for k, v in sorted(diff.items())},
        "templates": len({ex.metadata.template_id for ex in examples}),
        "answer_position": answer_position_test(examples) if examples else None,
    }


def validate(splits: dict[str, list[DecisionExample]], alpha: float = 0.001) -> dict[str, Any]:
    errors: list[str] = []
    errors += check_split_isolation(splits)
    for exs in splits.values():
        errors += check_request_isolation(exs)
        ids = [e.example_id for e in exs]
        if len(set(ids)) != len(ids):
            errors.append("duplicate example ids")
    summaries = {name: summarize(exs) for name, exs in splits.items()}
    warnings = []
    for name, s in summaries.items():
        ap = s["answer_position"]
        if ap and ap["p_value"] < alpha:
            warnings.append(f"{name}: answer position non-uniform (p={ap['p_value']:.2g})")
        for fam_name, rate in s["undetermined_rate_by_family"].items():
            if rate in (0.0, 1.0) and fam_name in ("conflicting_observations",
                                                   "missing_information"):
                warnings.append(f"{name}/{fam_name}: degenerate undetermined rate {rate}")
    return {"ok": not errors, "errors": errors[:50], "n_errors": len(errors),
            "warnings": warnings, "summaries": summaries}
