"""Centralized project identity and repository paths."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class ProjectIdentity:
    name: str
    slug: str
    benchmark_name: str
    schema_version: str
    generator_version: str
    protocol_version: str


@functools.cache
def project() -> ProjectIdentity:
    raw = yaml.safe_load((CONFIG_DIR / "project.yaml").read_text(encoding="utf-8"))
    return ProjectIdentity(**raw["project"])
