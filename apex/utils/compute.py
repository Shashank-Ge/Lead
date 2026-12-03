"""Analytical compute/cost estimates (research/compute-plan.md, section 2).

T_hours = N_tokens / (3600 * r_tokens_per_sec)  (aggregate throughput across the job)
C_GPU   = n_GPU * T_hours  (GPU-hours, assuming r is the *per-job* throughput on n GPUs)
C_total = C_GPU * R_hour + C_storage + C_API + C_network

These are estimates. The output is always labelled ``estimate`` and must be replaced
by measured values (profiling) before any spend decision.
"""

from __future__ import annotations

from typing import Any


def estimate(n_tokens: float, tokens_per_sec: float, n_gpus: int, rate_per_gpu_hour: float,
             storage: float = 0.0, api: float = 0.0, network: float = 0.0) -> dict[str, Any]:
    if tokens_per_sec <= 0 or n_gpus < 1 or n_tokens < 0 or rate_per_gpu_hour < 0:
        raise ValueError("invalid inputs")
    t_hours = n_tokens / (3600.0 * tokens_per_sec)
    gpu_hours = n_gpus * t_hours
    total = gpu_hours * rate_per_gpu_hour + storage + api + network
    return {"kind": "estimate", "wall_hours": t_hours, "gpu_hours": gpu_hours,
            "gpu_cost_usd": gpu_hours * rate_per_gpu_hour, "total_usd": total,
            "inputs": {"n_tokens": n_tokens, "tokens_per_sec": tokens_per_sec, "n_gpus": n_gpus,
                       "rate_per_gpu_hour": rate_per_gpu_hour, "storage": storage, "api": api,
                       "network": network}}
