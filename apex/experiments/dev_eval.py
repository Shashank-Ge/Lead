"""Milestone 1 development-split smoke evaluation of CPU-executable baselines.

Runs E000, E001, E002, E007, E008, E010 and E011 on the APEX-T *development* split
(never test/ood_test). Each experiment writes an immutable run record. All runs here
are EXPLORATORY. None is confirmatory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from apex.baselines.base import DecisionModelAdapter
from apex.baselines.classical import TfidfLogRegBaseline
from apex.baselines.majority import PriorBaseline
from apex.baselines.random import UniformBaseline
from apex.baselines.symbolic import (
    LastMentionHeuristic,
    NaiveRecencyHeuristic,
    SymbolicOracle,
    TemplateParserPipeline,
)
from apex.evaluation import statistics as st
from apex.evaluation.runner import (
    dump_report,
    run_predictions,
    score,
    strip_private,
    write_predictions,
)
from apex.experiments import registry
from apex.experiments.manifest import RunWriter
from apex.schemas.dataset import fingerprint, read_jsonl
from apex.schemas.decision import DecisionExample
from apex.utils.project import REPO_ROOT

DATA = REPO_ROOT / "datasets" / "generated" / "apex_t"
SEED = 0
PAIRWISE = [  # (A, B): is A better than B?
    ("b2-tfidf-logreg", "b1-prior"),
    ("e008-template-parser+symbolic", "b2-tfidf-logreg"),
    ("probe-naive-recency", "b2-tfidf-logreg"),
    ("b2-tfidf-logreg", "b2-tfidf-logreg-uncalibrated"),
]


def _load() -> dict[str, list[DecisionExample]]:
    return {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "development", "calibration")}


def _models(data: dict[str, list[DecisionExample]]) -> dict[str, tuple[str, DecisionModelAdapter]]:
    tr, ca = data["train"], data["calibration"]
    prior = PriorBaseline()
    prior.fit(tr)
    b2 = TfidfLogRegBaseline(seed=SEED)
    b2.fit(tr, ca)
    b2u = TfidfLogRegBaseline(seed=SEED, calibrate=False)
    b2u.fit(tr)
    b2u.model_id = "b2-tfidf-logreg-uncalibrated"
    parser = TemplateParserPipeline()
    parser.fit(tr, ca)
    last, rec = LastMentionHeuristic(), NaiveRecencyHeuristic()
    last.fit(tr, ca)
    rec.fit(tr, ca)
    oracle = SymbolicOracle.from_examples(data["development"])
    return {
        "b0-uniform": ("E000", UniformBaseline()),
        "b1-prior": ("E001", prior),
        "b2-tfidf-logreg": ("E002", b2),
        "b2-tfidf-logreg-uncalibrated": ("E010", b2u),
        "b7-symbolic-oracle-PRIVILEGED": ("E007", oracle),
        "e008-template-parser+symbolic": ("E008", parser),
        "probe-last-mention": ("E011", last),
        "probe-naive-recency": ("E011", rec),
    }


def main() -> dict[str, Any]:
    data = _load()
    dev = data["development"]
    ds_info = {
        "name": "apex-t", "version": "0.1.0-dev", "split": "development",
        "fingerprint": fingerprint(dev), "n": len(dev),
        "train_fingerprint": fingerprint(data["train"]),
        "calibration_fingerprint": fingerprint(data["calibration"]),
    }
    reports: dict[str, dict[str, Any]] = {}
    runs: dict[str, list[str]] = {}
    for mid, (exp, model) in _models(data).items():
        preds, wall = run_predictions(model, dev)
        rep = score(dev, preds, wall_seconds=wall)
        reports[mid] = rep
        w = RunWriter(exp, {"model_id": mid, "seed": SEED, "split": "development",
                            "protocol": "0.1.0-draft", "exploratory": True})
        pp = w.path(f"predictions/{mid}.jsonl")
        write_predictions(preds, pp)
        w.register(pp, "raw_predictions")
        rp = w.path("report.json")
        dump_report(strip_private(rep), rp)
        w.register(rp, "report")
        lims = ["exploratory development-split run; not confirmatory",
                "single seed", "synthetic in-distribution templates only"]
        if "PRIVILEGED" in mid:
            lims.append("privileged structured input; not comparable to text-only models")
        m = w.finalize(status="COMPLETED", dataset=ds_info, seeds=[SEED], limitations=lims,
                       metrics={"accuracy": rep["full_coverage"]["accuracy"],
                                "nll": rep["full_coverage"]["nll"]["nll"],
                                "brier": rep["full_coverage"]["brier"],
                                "ece_top_label_15": rep["calibration"]["ece_top_label_15"],
                                "aurc": rep["selective"]["aurc"],
                                "invalid_rate": rep["invalid_rate"]})
        runs.setdefault(exp, []).append(str(m.relative_to(REPO_ROOT)))

    # paired comparisons, clustered by surface template id
    clusters = [ex.metadata.template_id for ex in dev]
    comps: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    for a, b in PAIRWISE:
        ca = np.array(reports[a]["_per_example"]["correct"], dtype=float)
        cb = np.array(reports[b]["_per_example"]["correct"], dtype=float)
        acc = st.paired_bootstrap(ca - cb, clusters, n_boot=10_000, seed=SEED)
        nll = st.paired_metric_difference(np.array(reports[a]["_per_example"]["nll"]),
                                          np.array(reports[b]["_per_example"]["nll"]),
                                          clusters, n_boot=10_000, seed=SEED)
        mc = st.mcnemar_exact(ca.astype(bool), cb.astype(bool))
        key = f"{a} vs {b}"
        comps[key] = {"accuracy_diff": acc, "nll_diff": nll, "mcnemar": mc}
        pvals[key] = acc["p_one_sided"]
    comps["_holm_on_accuracy_one_sided"] = st.holm_bonferroni(pvals)
    summary = {
        "dataset": ds_info,
        "clusters": "metadata.template_id",
        "models": {k: {"accuracy": v["full_coverage"]["accuracy"],
                       "accuracy_ci95": st.wilson_interval(
                           round(v["full_coverage"]["accuracy"] * v["n"]), v["n"]),
                       "nll": v["full_coverage"]["nll"]["nll"],
                       "brier": v["full_coverage"]["brier"],
                       "ece_top_label_15": v["calibration"]["ece_top_label_15"],
                       "aurc": v["selective"]["aurc"],
                       "invalid_rate": v["invalid_rate"],
                       "answerable_acc": v["full_coverage"]["answerable"].get("accuracy"),
                       "unanswerable_acc": v["full_coverage"]["unanswerable"].get("accuracy"),
                       "by_family": {f: r.get("accuracy") for f, r in v["by_family"].items()},
                       "by_event_depth": {d: r.get("accuracy")
                                          for d, r in v["by_event_depth"].items()}}
                   for k, v in reports.items()},
        "paired_comparisons": comps,
        "runs": runs,
    }
    out = REPO_ROOT / "reports" / "milestone1-dev-baselines.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    reg = registry.load()
    for exp, paths in runs.items():
        cur = next(e for e in reg.experiments if e.experiment_id == exp)
        registry.set_status(reg, exp, registry.Status.COMPLETED, runs=cur.runs + paths,
                            conclusion="Exploratory development-split run recorded; see "
                                       "reports/milestone1-dev-baselines.json.")
    registry.save(reg)
    return summary


if __name__ == "__main__":
    s = main()
    for k, v in s["models"].items():
        print(f"{k:34s} acc={v['accuracy']:.4f} nll={v['nll']:.4f} brier={v['brier']:.4f} "
              f"ece={v['ece_top_label_15']:.4f} aurc={v['aurc']:.4f} inv={v['invalid_rate']:.3f}")
    print(Path("reports/milestone1-dev-baselines.json"))
