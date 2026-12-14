"""Dataset I/O (JSONL, Parquet), fingerprinting and schema migrations."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from apex.schemas.decision import SCHEMA_VERSION, DecisionExample
from apex.utils.hashing import sha256_obj

# Migration registry: version -> function(raw dict) -> raw dict at the next version.
# 1.0.0 is the first version, so there are no migrations yet. A future 1.1.0 adds
# MIGRATIONS["1.0.0"] = (_to_1_1_0, "1.1.0").
MIGRATIONS: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any]], str]] = {}


def migrate(raw: dict[str, Any]) -> dict[str, Any]:
    version = raw.get("schema_version")
    seen: set[str] = set()
    while version != SCHEMA_VERSION:
        if version not in MIGRATIONS or version in seen:
            raise ValueError(f"no migration path from schema_version={version!r}")
        seen.add(version)
        fn, version = MIGRATIONS[version]
        raw = fn(raw)
        raw["schema_version"] = version
    return raw


def example_to_dict(ex: DecisionExample) -> dict[str, Any]:
    return ex.model_dump(mode="json")


def example_from_dict(raw: dict[str, Any]) -> DecisionExample:
    return DecisionExample.model_validate_json(json.dumps(migrate(raw)))


def write_jsonl(examples: Iterable[DecisionExample], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(example_to_dict(ex), ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def iter_jsonl(path: Path) -> Iterator[DecisionExample]:
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield example_from_dict(json.loads(line))
            except Exception as e:  # re-raise with location
                raise ValueError(f"{path}:{lineno}: {e}") from e


def read_jsonl(path: Path) -> list[DecisionExample]:
    return list(iter_jsonl(path))


def write_parquet(examples: Iterable[DecisionExample], path: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [example_to_dict(ex) for ex in examples]
    table = pa.table(
        {
            "example_id": [r["example_id"] for r in rows],
            "schema_version": [r["schema_version"] for r in rows],
            "split": [r["metadata"]["split"] for r in rows],
            "scenario_family": [r["metadata"]["scenario_family"] for r in rows],
            "record": [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return len(rows)


def read_parquet(path: Path) -> list[DecisionExample]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["record"])
    return [example_from_dict(json.loads(s)) for s in table.column("record").to_pylist()]


def read_dataset(path: Path) -> list[DecisionExample]:
    if path.suffix == ".parquet":
        return read_parquet(path)
    return read_jsonl(path)


def fingerprint(examples: Iterable[DecisionExample]) -> str:
    """Order-independent SHA-256 over canonical example records."""
    hashes = sorted(sha256_obj(example_to_dict(ex)) for ex in examples)
    return sha256_obj(hashes)


def model_visible_fingerprint(examples: Iterable[DecisionExample]) -> str:
    """Fingerprint of only what models see (used for prompt/input freeze)."""
    hashes = sorted(sha256_obj(ex.to_request().model_dump(mode="json")) for ex in examples)
    return sha256_obj(hashes)
