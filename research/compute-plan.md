# Compute plan (v0.1)

**No spend is authorized.** The 300 GPU-hour figure is a planning assumption (CLAUDE.md §18).
Milestone 1 used 0 GPU-hours and $0 on APIs. All runs were on a 4-vCPU Codespace.

## 1. Milestone 1 actuals

| Item | Measured |
|---|---|
| APEX-T dev build (5,980 examples) | ~5 s CPU |
| Full test suite | ~45 s CPU |
| Dev evaluation of 8 baselines (481 examples) | ~10 s wall |
| GPU-hours | 0 |
| Paid API cost | $0 |

## 2. Estimation model

$T_{\rm hours}=N_{\rm tokens}/(3600\,r)$, $C_{\rm GPU}=n_{\rm GPU}T_{\rm hours}$,
$C_{\rm total}=C_{\rm GPU}R_{\rm hour}+C_{\rm storage}+C_{\rm API}+C_{\rm network}$.
Implemented in `apex/utils/compute.py` (`make`, or `scripts/estimate_compute.py`). Output is
always labelled `estimate`.

**Token volume for APEX-T (measured).** Median context is about 1,500 characters (dev), so
roughly 400-500 tokens per example under a ~3.5 chars/token assumption. That assumption must
be replaced by the chosen tokenizer's count. 5 options add negligible tokens for
letter-logit readout.

*Illustrative only. The rate and throughput below are hypothetical placeholders, not
quotes or measurements.* LoRA fine-tuning on 50k examples × 500 tokens × 3 epochs = 7.5e7
tokens. At a hypothetical 2,000 training tokens/s on one GPU, that is 10.4 GPU-hours per seed,
or 31 GPU-hours for 3 seeds. The cost requires a real quote.

## 3. GPU options

Hourly prices, availability and spot-interruption rates for A100, H100, H200, L40S, RTX
4090/5090 and others were **not researched in this session** (`configs/compute.yaml`:
`REQUIRES_QUOTE`). Selection criteria, in order:
1. VRAM sufficient for a 4B model in bf16 with LoRA (about 24 GB minimum, ideally 40-80 GB
   for longer contexts).
2. Measured tokens/s per dollar on our actual workload.
3. Interruption risk vs checkpoint interval.

## 4. Proposed Milestone 2 envelope (for approval, not authorized)

| Phase | Scope | Rough GPU-h (assumption-based) |
|---|---|---|
| Inference feasibility | B4 letter-logit on dev for 2-3 open models, 0.5B-4B | 2-5 |
| Smoke fine-tunes | LoRA on 5k examples, 1 seed | 2-4 |
| Backbone comparison | 2 backbones × 3 seeds, LoRA | 30-60 |
| Contingency | — | 20% |

Before any of this: measured throughput from a 15-minute smoke run, stop conditions (NaN loss,
no dev improvement after N steps), checkpoints every 30 minutes, and auto-shutdown after 15
idle minutes.
