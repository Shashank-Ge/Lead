"""Experiment registry (experiments/registry.yaml) with validated, exportable records.

The registry YAML holds the *plan and current status* of each experiment. Every
execution produces an immutable run record under ``experiments/runs/<exp>/<run_id>/``
(see ``manifest.py``). A status of COMPLETED requires at least one run record whose
outputs verify by hash. ``verify_registry`` enforces this.
"""

from __future__ import annotations

import csv
import io
import json
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from apex.utils.hashing import sha256_file
from apex.utils.project import REPO_ROOT

REGISTRY_PATH = REPO_ROOT / "experiments" / "registry.yaml"
RUNS_DIR = REPO_ROOT / "experiments" / "runs"


class Status(StrEnum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    INVALIDATED = "INVALIDATED"


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(pattern=r"^E\d{3}[a-z]?$")
    hypothesis_id: str | None = None
    title: str
    description: str
    status: Status
    milestone: int
    baseline_ids: list[str] = Field(default_factory=list)
    dataset: str | None = None
    blocked_by: list[str] = Field(default_factory=list)
    runs: list[str] = Field(default_factory=list)  # relative paths of run manifests
    conclusion: str | None = None
    limitations: list[str] = Field(default_factory=list)
    notes: str | None = None


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    registry_version: str
    experiments: list[Experiment]


def load(path: Path = REGISTRY_PATH) -> Registry:
    reg = Registry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    ids = [e.experiment_id for e in reg.experiments]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate experiment ids")
    return reg


def save(reg: Registry, path: Path = REGISTRY_PATH) -> None:
    data = reg.model_dump(mode="json", exclude_none=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
                    encoding="utf-8")


def verify_registry(reg: Registry, root: Path = REPO_ROOT) -> list[str]:
    errs = []
    for e in reg.experiments:
        if e.status is Status.COMPLETED and not e.runs:
            errs.append(f"{e.experiment_id}: COMPLETED without run records")
        if e.status is Status.BLOCKED and not e.blocked_by:
            errs.append(f"{e.experiment_id}: BLOCKED without blocker")
        for r in e.runs:
            mpath = root / r
            if not mpath.exists():
                errs.append(f"{e.experiment_id}: missing run manifest {r}")
                continue
            m = json.loads(mpath.read_text(encoding="utf-8"))
            for art in m.get("artifacts", []):
                ap = root / art["path"]
                if not ap.exists():
                    errs.append(f"{e.experiment_id}: missing artifact {art['path']}")
                elif sha256_file(ap) != art["sha256"]:
                    errs.append(f"{e.experiment_id}: hash mismatch {art['path']}")
    return errs


def export(reg: Registry, fmt: str) -> str:
    rows = [e.model_dump(mode="json") for e in reg.experiments]
    if fmt == "json":
        return json.dumps(rows, indent=2)
    if fmt == "csv":
        buf = io.StringIO()
        cols = ["experiment_id", "hypothesis_id", "title", "status", "milestone", "dataset",
                "blocked_by", "runs", "conclusion"]
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()})
        return buf.getvalue()
    raise ValueError(fmt)


def set_status(reg: Registry, exp_id: str, status: Status, **updates: Any) -> Registry:
    for e in reg.experiments:
        if e.experiment_id == exp_id:
            e.status = status
            for k, v in updates.items():
                setattr(e, k, v)
            return reg
    raise KeyError(exp_id)
