"""Immutable run manifests.

A run directory ``experiments/runs/<exp>/<run_id>/`` contains:
``manifest.json``, ``predictions/<model>.jsonl`` and ``report.json``. ``run_id`` is a
UTC timestamp plus a short config hash. Existing run directories are never overwritten.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from apex.utils.hashing import sha256_file, sha256_obj
from apex.utils.project import REPO_ROOT

KEY_PACKAGES = ("numpy", "scipy", "scikit-learn", "pydantic", "pyarrow", "PyYAML")


def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain"))}


def dependency_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in KEY_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def hardware() -> dict[str, Any]:
    import os

    return {"machine": platform.machine(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "gpu": None, "python": sys.version.split()[0]}


class RunWriter:
    def __init__(self, experiment_id: str, config: dict[str, Any],
                 runs_dir: Path = REPO_ROOT / "experiments" / "runs") -> None:
        self.experiment_id = experiment_id
        self.config = config
        self.config_hash = sha256_obj(config)
        self.started = datetime.now(UTC)
        run_id = self.started.strftime("%Y%m%dT%H%M%SZ") + "-" + self.config_hash[:8]
        self.dir = runs_dir / experiment_id / run_id
        if self.dir.exists():
            raise FileExistsError(f"run directory exists (immutable): {self.dir}")
        self.dir.mkdir(parents=True)
        self.artifacts: list[dict[str, str]] = []

    def path(self, rel: str) -> Path:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def register(self, p: Path, kind: str) -> None:
        self.artifacts.append({"path": str(p.relative_to(REPO_ROOT)), "kind": kind,
                               "sha256": sha256_file(p)})

    def finalize(self, *, status: str, dataset: dict[str, Any], metrics: dict[str, Any],
                 seeds: list[int], limitations: list[str], notes: str = "") -> Path:
        manifest = {
            "experiment_id": self.experiment_id,
            "run_id": self.dir.name,
            "status": status,
            "git": git_state(),
            "config": self.config,
            "config_hash": self.config_hash,
            "dataset": dataset,
            "random_seeds": seeds,
            "hardware": hardware(),
            "precision": "float64 (CPU, numpy/scikit-learn)",
            "dependencies": dependency_versions(),
            "started_at": self.started.isoformat(),
            "completed_at": datetime.now(UTC).isoformat(),
            "gpu_hours": 0.0,
            "estimated_cost_usd": 0.0,
            "actual_cost_usd": 0.0,
            "metrics": metrics,
            "artifacts": self.artifacts,
            "limitations": limitations,
            "notes": notes,
        }
        out = self.dir / "manifest.json"
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out
