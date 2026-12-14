"""Build APEX-T datasets from a config: generate -> label -> verify -> render -> split.

Labels are produced by the declarative engine and *must* agree with the independent
replay engine and with the generator's intended answer. Any disagreement aborts the
build. Nothing is silently dropped.
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from apex.data.event_generator import FAMILIES, GenParams, GenResult
from apex.data.question_generator import build_answer_space
from apex.data.reference_replay import replay
from apex.data.renderers import render
from apex.data.splitter import assign_split, program_hash, structure_hash
from apex.data.state_machine import DeclarativeEngine, SetEvent, Status
from apex.schemas.dataset import fingerprint, write_jsonl
from apex.schemas.decision import (
    DecisionExample,
    DecisionInput,
    ExampleMetadata,
    Option,
    Provenance,
    Split,
    Target,
    TaskType,
)
from apex.utils.project import project


class LabelDisagreementError(RuntimeError):
    pass


@dataclass(frozen=True)
class PoolConfig:
    name: str
    seed: str
    per_family: int
    depths: tuple[int, ...]
    distractors: tuple[int, ...]
    entities: tuple[int, ...]
    dependency_depths: tuple[int, ...]
    template_set: str
    families: tuple[str, ...]
    fixed_split: Split | None = None  # e.g. OOD pool -> ood_test


def load_config(path: Path) -> tuple[dict[str, Any], list[PoolConfig]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    pools = []
    for p in raw["pools"]:
        fams = tuple(p.get("families") or FAMILIES)
        unknown = set(fams) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families: {unknown}")
        pools.append(PoolConfig(
            name=p["name"], seed=str(p["seed"]), per_family=int(p["per_family"]),
            depths=tuple(p["depths"]), distractors=tuple(p["distractors"]),
            entities=tuple(p["entities"]), dependency_depths=tuple(p["dependency_depths"]),
            template_set=p["template_set"], families=fams,
            fixed_split=Split(p["fixed_split"]) if p.get("fixed_split") else None,
        ))
    return raw, pools


def _order_inversions(gen: GenResult) -> int:
    times = [e.time for e in gen.program.events]
    return sum(1 for i, j in itertools.combinations(range(len(times)), 2) if times[i] > times[j])


def make_example(gen: GenResult, *, pool: PoolConfig, index: int, seed_key: str) -> DecisionExample:
    eng = DeclarativeEngine(gen.program)
    answer = eng.answer()
    ref = replay(gen.program)
    if answer != ref:
        raise LabelDisagreementError(f"{seed_key}: declarative={answer!r} replay={ref!r}")
    intended = None if isinstance(answer, Status) else answer
    if intended != gen.intended:
        raise LabelDisagreementError(f"{seed_key}: engine={answer!r} generator={gen.intended!r}")

    rng = random.Random(seed_key + ":surface")
    rend = render(gen.program, pool.template_set, rng)
    space = build_answer_space(gen, answer, rng)
    struct = structure_hash(gen.program)
    split = pool.fixed_split or assign_split(struct)
    q = gen.program.query
    key_events = [e for e in gen.program.events
                  if isinstance(e, SetEvent) and (e.entity, e.prop) == (q.entity, q.prop)]
    sets = [e for e in gen.program.events if isinstance(e, SetEvent)]
    ident = project()
    return DecisionExample(
        example_id=f"apext-{pool.name}-{gen.family}-{index:05d}",
        input=DecisionInput(
            task_type=TaskType.CATEGORICAL,
            state=rend.state,
            question=rend.question,
            options=tuple(Option(id=i, text=t) for i, t in space.options),
        ),
        target=Target(
            task_type=TaskType.CATEGORICAL,
            correct_option_ids=(space.correct_id,),
            distribution={oid: 1.0 if oid == space.correct_id else 0.0 for oid, _ in space.options},
            answerable=intended is not None,
            label_source="deterministic_execution",
        ),
        metadata=ExampleMetadata(
            split=split,
            scenario_family=gen.family,
            template_id=rend.template_id,
            program_hash=program_hash(gen.program),
            structure_hash=struct,
            provenance=Provenance(
                source=f"{ident.benchmark_name} synthetic generator",
                license="project-internal (synthetic; no third-party content)",
                generator_version=ident.generator_version,
                generation_seed=None,
            ),
            difficulty={
                "event_depth": len(key_events),
                "total_events": len(gen.program.events),
                "distractor_count": gen.params.distractors,
                "entity_count": len({e.entity for e in sets}),
                "property_count": len({e.prop for e in sets}),
                "dependency_depth": gen.params.dependency_depth
                if gen.family in ("conditional_update", "dependent_updates") else 0,
                "order_inversions": _order_inversions(gen),
                "context_chars": len(rend.state),
                "source_count": len({e.source for e in gen.program.events}),
            },
            annotation={"resolved_status": str(answer) if isinstance(answer, Status) else "VALUE",
                        "seed_key": seed_key, "program": gen.program.to_dict()},
            state_trace=None,
        ),
    )


def generate_pool(pool: PoolConfig) -> list[DecisionExample]:
    out: list[DecisionExample] = []
    for fam in pool.families:
        fn = FAMILIES[fam]
        for i in range(pool.per_family):
            key = f"{pool.seed}:{pool.name}:{fam}:{i}"
            rng = random.Random(key)
            params = GenParams(
                depth=rng.choice(pool.depths), distractors=rng.choice(pool.distractors),
                entities=rng.choice(pool.entities),
                dependency_depth=rng.choice(pool.dependency_depths),
            )
            gen = fn(rng, params)
            out.append(make_example(gen, pool=pool, index=i, seed_key=key))
    return out


def dedupe(examples: list[DecisionExample]) -> tuple[list[DecisionExample], int]:
    seen: set[str] = set()
    kept = []
    for ex in examples:
        if ex.metadata.program_hash in seen:
            continue
        seen.add(ex.metadata.program_hash)
        kept.append(ex)
    return kept, len(examples) - len(kept)


PUBLIC_SPLITS = (Split.TRAIN, Split.DEVELOPMENT, Split.CALIBRATION)
SEALED_SPLITS = (Split.TEST, Split.OOD_TEST)


def build(config_path: Path, out_dir: Path, sealed_dir: Path) -> dict[str, Any]:
    raw, pools = load_config(config_path)
    examples: list[DecisionExample] = []
    for pool in pools:
        examples.extend(generate_pool(pool))
    examples, n_dupes = dedupe(examples)
    by_split: dict[Split, list[DecisionExample]] = {s: [] for s in Split}
    for ex in examples:
        by_split[ex.metadata.split].append(ex)

    manifest: dict[str, Any] = {
        "dataset": raw["dataset"]["name"],
        "dataset_version": raw["dataset"]["version"],
        "generator_version": project().generator_version,
        "config_file": str(config_path),
        "exact_duplicates_removed": n_dupes,
        "splits": {},
    }
    for split, exs in by_split.items():
        if not exs:
            continue
        sealed = split in SEALED_SPLITS
        path = (sealed_dir if sealed else out_dir) / f"{split.value}.jsonl"
        write_jsonl(exs, path)
        manifest["splits"][split.value] = {
            "n": len(exs),
            "sealed": sealed,
            "path": str(path),
            "fingerprint": fingerprint(exs),
            "families": dict(Counter(e.metadata.scenario_family for e in exs)),
        }
    return manifest


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
