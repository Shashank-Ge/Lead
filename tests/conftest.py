from __future__ import annotations

import random
from pathlib import Path

import pytest

from apex.data.build import PoolConfig, generate_pool
from apex.data.event_generator import FAMILIES
from apex.schemas.decision import DecisionExample


@pytest.fixture(scope="session")
def small_pool() -> list[DecisionExample]:
    pool = PoolConfig(name="t", seed="test-seed", per_family=25, depths=(1, 2, 4, 8),
                      distractors=(0, 2, 4), entities=(2, 3), dependency_depths=(1, 2, 3),
                      template_set="A", families=tuple(FAMILIES))
    return generate_pool(pool)


@pytest.fixture
def rng() -> random.Random:
    return random.Random(0)


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path
