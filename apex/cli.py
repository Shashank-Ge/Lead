"""APEX command-line interface. Run ``apex --help`` (or ``python -m apex.cli``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from apex.utils.project import REPO_ROOT

GEN_DIR = REPO_ROOT / "datasets" / "generated" / "apex_t"
SEALED_DIR = REPO_ROOT / "datasets" / "sealed" / "apex_t"
MANIFEST = REPO_ROOT / "datasets" / "manifests" / "apex_t-0.1.0-dev.json"


def json_schemas() -> dict[str, Any]:
    from apex.schemas.decision import DecisionExample, DecisionRequest
    from apex.schemas.prediction import DecisionPrediction

    return {
        "decision.schema.json": DecisionExample.model_json_schema(),
        "request.schema.json": DecisionRequest.model_json_schema(),
        "prediction.schema.json": DecisionPrediction.model_json_schema(),
    }


def _splits(include_sealed: bool) -> dict[str, list[Any]]:
    from apex.schemas.dataset import read_jsonl

    dirs = [GEN_DIR, SEALED_DIR] if include_sealed else [GEN_DIR]
    return {p.stem: read_jsonl(p) for d in dirs if d.exists() for p in sorted(d.glob("*.jsonl"))}


def cmd_schemas(_: argparse.Namespace) -> int:
    out = REPO_ROOT / "schemas"
    out.mkdir(exist_ok=True)
    for name, schema in json_schemas().items():
        (out / name).write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        print(f"wrote schemas/{name}")
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    from apex.data.build import build, write_manifest

    m = build(Path(a.config), GEN_DIR, SEALED_DIR)
    write_manifest(m, MANIFEST)
    for s, info in m["splits"].items():
        print(f"{s:12s} n={info['n']:5d} sealed={info['sealed']} fp={info['fingerprint'][:16]}")
    return 0


def cmd_validate(a: argparse.Namespace) -> int:
    from apex.data.validation import validate

    rep = validate(_splits(include_sealed=a.include_sealed))
    for name in ("test", "ood_test"):  # never publish label-derived statistics of sealed splits
        if name in rep["summaries"]:
            rep["summaries"][name] = {"n": rep["summaries"][name]["n"],
                                      "label_statistics": "withheld (sealed split)"}
    out = REPO_ROOT / "reports" / "data-validation.json"
    out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"ok={rep['ok']} errors={rep['n_errors']} warnings={len(rep['warnings'])} -> {out.name}")
    for w in rep["warnings"]:
        print("WARN", w)
    for e in rep["errors"]:
        print("ERROR", e)
    return 0 if rep["ok"] else 1


def cmd_stats(a: argparse.Namespace) -> int:
    from apex.data.validation import summarize
    from apex.schemas.dataset import read_dataset

    print(json.dumps(summarize(read_dataset(Path(a.path))), indent=2))
    return 0


def cmd_validate_file(a: argparse.Namespace) -> int:
    from apex.schemas.dataset import read_dataset

    try:
        n = len(read_dataset(Path(a.path)))
    except ValueError as e:
        print(f"INVALID: {e}")
        return 1
    print(f"valid: {n} examples")
    return 0


def cmd_audit(_: argparse.Namespace) -> int:
    from apex.data.contamination import audit

    rep = audit(_splits(include_sealed=True))
    rep["scope_note"] = ("Within-project leakage only. Upstream pretraining contamination of "
                         "third-party models is unknown and cannot be audited here.")
    out = REPO_ROOT / "reports" / "contamination-audit.json"
    out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    leaks = {k: {d: v[d] for d in ("exact", "normalized", "structure", "program")
                 if v[d]} for k, v in rep["pairs"].items()}
    leaks = {k: v for k, v in leaks.items() if v}
    rel = out.relative_to(REPO_ROOT)
    print(f"-> {rel}; strict-detector cross-split overlaps: {leaks or 'none'}")
    return 1 if leaks else 0


def cmd_smoke(_: argparse.Namespace) -> int:
    from apex.baselines.majority import PriorBaseline
    from apex.baselines.random import UniformBaseline
    from apex.evaluation.runner import run_predictions, score

    sp = _splits(include_sealed=False)
    dev = sp["development"][:50]
    prior = PriorBaseline()
    prior.fit(sp["train"])
    for m in (UniformBaseline(), prior):
        preds, _wall = run_predictions(m, dev)
        r = score(dev, preds)
        print(f"{m.model_id:12s} acc={r['full_coverage']['accuracy']:.3f} "
              f"nll={r['full_coverage']['nll']['nll']:.3f} invalid={r['invalid_rate']:.3f}")
    return 0


def cmd_evaluate_dev(_: argparse.Namespace) -> int:
    from apex.experiments import dev_eval

    s = dev_eval.main()
    for k, v in s["models"].items():
        print(f"{k:34s} acc={v['accuracy']:.4f} nll={v['nll']:.4f} brier={v['brier']:.4f} "
              f"ece={v['ece_top_label_15']:.4f} aurc={v['aurc']:.4f}")
    return 0


def cmd_freeze(a: argparse.Namespace) -> int:
    from apex.experiments import freeze

    if freeze.FREEZE_PATH.exists() and not a.force:
        print("freeze exists; bump protocol_version and pass --force to supersede")
        return 1
    m = freeze.create(status=a.status)
    freeze.write(m)
    print(f"wrote {freeze.FREEZE_PATH.relative_to(REPO_ROOT)} ({len(m['files'])} files)")
    return 0


def cmd_verify_freeze(_: argparse.Namespace) -> int:
    from apex.experiments import freeze

    errs = freeze.verify()
    print("freeze OK" if not errs else "\n".join(errs))
    return 1 if errs else 0


def cmd_export_registry(a: argparse.Namespace) -> int:
    from apex.experiments import registry

    reg = registry.load()
    errs = registry.verify_registry(reg)
    for fmt in ("json", "csv"):
        (REPO_ROOT / "reports" / f"registry.{fmt}").write_text(registry.export(reg, fmt))
    print(f"exported reports/registry.json, reports/registry.csv; verification errors: {errs or 0}")
    return 1 if errs else 0


def cmd_estimate(a: argparse.Namespace) -> int:
    from apex.utils.compute import estimate

    print(json.dumps(estimate(a.tokens, a.tokens_per_sec, a.gpus, a.rate, a.storage, a.api,
                              a.network), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="apex")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("schemas").set_defaults(fn=cmd_schemas)
    g = sub.add_parser("generate-dev-data")
    g.add_argument("--config", default=str(REPO_ROOT / "configs" / "apex_t.yaml"))
    g.set_defaults(fn=cmd_generate)
    v = sub.add_parser("validate-data")
    v.add_argument("--include-sealed", action="store_true",
                   help="also run structural checks on sealed splits (labels are not reported)")
    v.set_defaults(fn=cmd_validate)
    s = sub.add_parser("stats")
    s.add_argument("path")
    s.set_defaults(fn=cmd_stats)
    vf = sub.add_parser("validate-file")
    vf.add_argument("path")
    vf.set_defaults(fn=cmd_validate_file)
    sub.add_parser("audit-contamination").set_defaults(fn=cmd_audit)
    sub.add_parser("baseline-smoke").set_defaults(fn=cmd_smoke)
    sub.add_parser("evaluate-dev").set_defaults(fn=cmd_evaluate_dev)
    f = sub.add_parser("freeze-benchmarks")
    f.add_argument("--force", action="store_true")
    f.add_argument("--status", default="DRAFT", choices=["DRAFT", "FROZEN"])
    f.set_defaults(fn=cmd_freeze)
    sub.add_parser("verify-freeze").set_defaults(fn=cmd_verify_freeze)
    sub.add_parser("export-registry").set_defaults(fn=cmd_export_registry)
    e = sub.add_parser("estimate-compute")
    e.add_argument("--tokens", type=float, required=True)
    e.add_argument("--tokens-per-sec", type=float, required=True)
    e.add_argument("--gpus", type=int, default=1)
    e.add_argument("--rate", type=float, required=True, help="USD per GPU-hour")
    e.add_argument("--storage", type=float, default=0.0)
    e.add_argument("--api", type=float, default=0.0)
    e.add_argument("--network", type=float, default=0.0)
    e.set_defaults(fn=cmd_estimate)
    args = p.parse_args(argv)
    rc: int = args.fn(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
