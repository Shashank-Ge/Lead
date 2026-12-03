"""Benchmark freeze manifest: create and verify.

The freeze records hashes of everything that defines the evaluation: dataset split
fingerprints (full and model-visible), configs, generator / renderer / metric source
files, and JSON Schemas. ``verify`` recomputes them and reports every mismatch. A
protocol change requires a new ``protocol_version`` and an entry in
research/benchmark-protocol.md ("Change log"). The old freeze file is kept.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apex.schemas.dataset import fingerprint, model_visible_fingerprint, read_jsonl
from apex.utils.hashing import sha256_file
from apex.utils.project import REPO_ROOT, project

FREEZE_PATH = REPO_ROOT / "research" / "benchmark-freeze.json"
HASHED_GLOBS = (
    "configs/*.yaml",
    "configs/baselines/*.yaml",
    "apex/data/*.py",
    "apex/evaluation/*.py",
    "apex/schemas/*.py",
    "schemas/*.json",
)
SPLIT_FILES = {
    "train": "datasets/generated/apex_t/train.jsonl",
    "development": "datasets/generated/apex_t/development.jsonl",
    "calibration": "datasets/generated/apex_t/calibration.jsonl",
    "test": "datasets/sealed/apex_t/test.jsonl",
    "ood_test": "datasets/sealed/apex_t/ood_test.jsonl",
}


def _file_hashes(root: Path) -> dict[str, str]:
    out = {}
    for g in HASHED_GLOBS:
        for p in sorted(root.glob(g)):
            if p.name == "__init__.py":
                continue
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def _split_hashes(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rel in SPLIT_FILES.items():
        p = root / rel
        if not p.exists():
            out[name] = None
            continue
        exs = read_jsonl(p)
        out[name] = {"path": rel, "n": len(exs), "fingerprint": fingerprint(exs),
                     "model_visible_fingerprint": model_visible_fingerprint(exs),
                     "sealed": name in ("test", "ood_test")}
    return out


def create(root: Path = REPO_ROOT, status: str = "DRAFT") -> dict[str, Any]:
    ident = project()
    return {
        "protocol_version": ident.protocol_version,
        "status": status,  # DRAFT until Milestone 1 review; FROZEN before confirmatory runs
        "created_at": datetime.now(UTC).isoformat(),
        "benchmark": ident.benchmark_name,
        "schema_version": ident.schema_version,
        "generator_version": ident.generator_version,
        "splits": _split_hashes(root),
        "files": _file_hashes(root),
    }


def write(manifest: dict[str, Any], path: Path = FREEZE_PATH) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify(path: Path = FREEZE_PATH, root: Path = REPO_ROOT) -> list[str]:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    now = create(root)
    errs = []
    for k in ("protocol_version", "schema_version", "generator_version"):
        if frozen[k] != now[k]:
            errs.append(f"{k}: frozen {frozen[k]} != current {now[k]}")
    for f, h in frozen["files"].items():
        cur = now["files"].get(f)
        if cur is None:
            errs.append(f"missing file {f}")
        elif cur != h:
            errs.append(f"changed file {f}")
    for f in set(now["files"]) - set(frozen["files"]):
        errs.append(f"new unfrozen file {f}")
    for s, info in frozen["splits"].items():
        cur = now["splits"].get(s)
        if info is None:
            continue
        if cur is None:
            if info.get("sealed"):
                continue  # sealed split not present on this machine: cannot verify, not an error
            errs.append(f"split {s} missing")
        elif cur["fingerprint"] != info["fingerprint"]:
            errs.append(f"split {s} fingerprint changed")
    return errs
