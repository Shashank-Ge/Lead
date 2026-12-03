from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from apex.schemas.dataset import (
    fingerprint,
    migrate,
    read_jsonl,
    read_parquet,
    write_jsonl,
    write_parquet,
)
from apex.schemas.decision import DecisionExample, DecisionInput, Option, Target, TaskType
from apex.schemas.prediction import (
    DecisionPrediction,
    PredictionStatus,
    PredictionValidationError,
    validate_prediction,
)


def test_roundtrip_jsonl_parquet(small_pool: list[DecisionExample], tmp: Path) -> None:
    write_jsonl(small_pool, tmp / "a.jsonl")
    write_parquet(small_pool, tmp / "a.parquet")
    a = read_jsonl(tmp / "a.jsonl")
    b = read_parquet(tmp / "a.parquet")
    assert a == small_pool == b
    assert fingerprint(a) == fingerprint(b) == fingerprint(reversed(small_pool))


def test_request_has_no_target_or_metadata(small_pool: list[DecisionExample]) -> None:
    ex = small_pool[0]
    req = json.dumps(ex.to_request().model_dump(mode="json"))
    for leak in ("correct_option_ids", "scenario_family", "structure_hash", "split",
                 ex.example_id, "seed_key"):
        assert leak not in req


def test_categorical_target_must_be_normalized() -> None:
    with pytest.raises(ValidationError):
        Target(task_type=TaskType.CATEGORICAL, correct_option_ids=("a",),
               distribution={"a": 0.7, "b": 0.7}, label_source="dataset_label")


def test_multilabel_target_not_normalized() -> None:
    t = Target(task_type=TaskType.MULTILABEL, correct_option_ids=("a", "b"),
               distribution={"a": 0.9, "b": 0.8}, label_source="dataset_label")
    assert sum(t.distribution.values()) > 1


def test_duplicate_option_ids_rejected() -> None:
    with pytest.raises(ValidationError):
        DecisionInput(task_type=TaskType.CATEGORICAL, state="s", question="q",
                      options=(Option(id="a", text="x"), Option(id="a", text="y")))


def test_binary_requires_two_options() -> None:
    with pytest.raises(ValidationError):
        DecisionInput(task_type=TaskType.BINARY, state="s", question="q",
                      options=(Option(id="a", text="x"), Option(id="b", text="y"),
                               Option(id="c", text="z")))


def test_unknown_schema_version_rejected() -> None:
    with pytest.raises(ValueError):
        migrate({"schema_version": "0.0.1"})


def test_prediction_validation(small_pool: list[DecisionExample]) -> None:
    req = small_pool[0].to_request()
    ids = req.input.option_ids
    good = DecisionPrediction(request_id=req.request_id, model_id="m",
                              probabilities={i: 1 / len(ids) for i in ids})
    validate_prediction(good, req)
    bad_sum = good.model_copy(update={"probabilities": {i: 0.5 for i in ids}})
    missing = good.model_copy(update={"probabilities": {ids[0]: 1.0}})
    neg = good.model_copy(update={"probabilities": {**{i: 0.3 for i in ids}, ids[0]: -0.2}})
    timeout = good.model_copy(update={"status": PredictionStatus.TIMEOUT})
    wrong_id = good.model_copy(update={"request_id": "x"})
    for p in (bad_sum, missing, neg, timeout, wrong_id):
        with pytest.raises(PredictionValidationError):
            validate_prediction(p, req)


def test_json_schema_files_in_sync() -> None:
    from apex.cli import json_schemas
    root = Path(__file__).resolve().parents[2] / "schemas"
    for name, schema in json_schemas().items():
        assert json.loads((root / name).read_text()) == schema, f"{name} stale: run make schemas"
