"""Latency, throughput and cost summaries.

Cold-start requests (the first ``warmup`` requests) are reported separately and excluded
from warm statistics. Hosted-API latency (network-inclusive) and local model-only
latency must never be pooled. The ``measurement`` field records which one this is.
GPU memory is recorded only when torch with CUDA is available. Otherwise it is
reported as None, never estimated.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np


def latency_summary(latencies_ms: Sequence[float], warmup: int = 0) -> dict[str, Any]:
    lat = np.asarray([x for x in latencies_ms if x is not None], dtype=float)
    cold, warm = lat[:warmup], lat[warmup:]

    def pct(a: np.ndarray) -> dict[str, float | None]:
        if a.size == 0:
            return {"p50": None, "p95": None, "p99": None, "mean": None}
        p50, p95, p99 = np.percentile(a, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(a.mean())}

    return {"n": int(lat.size), "warmup": warmup, "cold": pct(cold), "warm": pct(warm)}


def efficiency_report(
    latencies_ms: Sequence[float],
    wall_seconds: float,
    n_correct: int,
    n_total: int,
    n_failed: int,
    n_timeout: int,
    cost_usd: float | None,
    measurement: Literal["local_model_only", "local_end_to_end", "hosted_api_network_inclusive"],
    warmup: int = 0,
    batch_size: int = 1,
    concurrency: int = 1,
) -> dict[str, Any]:
    return {
        "measurement": measurement,
        "latency_ms": latency_summary(latencies_ms, warmup),
        "throughput_per_s": n_total / wall_seconds if wall_seconds > 0 else None,
        "failure_rate": n_failed / n_total if n_total else None,
        "timeout_rate": n_timeout / n_total if n_total else None,
        "cost_usd": cost_usd,
        "cost_per_1k_decisions": None if cost_usd is None else 1000 * cost_usd / max(1, n_total),
        "cost_per_correct": None if cost_usd is None or n_correct == 0 else cost_usd / n_correct,
        "batch_size": batch_size,
        "concurrency": concurrency,
        "gpu_memory": gpu_memory(),
        "environment": environment(),
    }


def gpu_memory() -> dict[str, float] | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}


def environment() -> dict[str, Any]:
    import os

    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__}
