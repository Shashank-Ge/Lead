"""Profile a CPU baseline's latency/throughput on N development requests.

Usage: python scripts/profile_inference.py --model b2 --n 200 --warmup 10
GPU models are not profiled here (BLK-1). This script never calls paid APIs.
"""

from __future__ import annotations

import argparse
import json
import time

from apex.baselines.classical import TfidfLogRegBaseline
from apex.baselines.majority import PriorBaseline
from apex.baselines.random import UniformBaseline
from apex.baselines.symbolic import TemplateParserPipeline
from apex.cli import GEN_DIR
from apex.evaluation.profiling import efficiency_report
from apex.schemas.dataset import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["b0", "b1", "b2", "e008"], default="b2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    train = read_jsonl(GEN_DIR / "train.jsonl")
    dev = read_jsonl(GEN_DIR / "development.jsonl")[: a.n]
    models = {"b0": UniformBaseline, "b1": PriorBaseline, "b2": TfidfLogRegBaseline,
              "e008": TemplateParserPipeline}
    m = models[a.model]()
    if hasattr(m, "fit"):
        m.fit(train)
    lat, correct = [], 0
    t0 = time.perf_counter()
    for ex in dev:
        s = time.perf_counter()
        p = m.predict(ex.to_request())
        lat.append(1000 * (time.perf_counter() - s))
        top = max(p.probabilities, key=p.probabilities.__getitem__)
        correct += top == ex.target.correct_option_ids[0]
    wall = time.perf_counter() - t0
    rep = efficiency_report(lat, wall, correct, len(dev), 0, 0, cost_usd=0.0,
                            measurement="local_model_only", warmup=a.warmup)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
