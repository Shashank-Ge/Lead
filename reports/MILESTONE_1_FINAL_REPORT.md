# Milestone 1 final report: APEX-1 research specification

**Date:** 2026-12-03 · **Branch:** `milestone-1/foundation`
**Final status: PARTIALLY COMPLETE.** Mandatory gates remain unmet (§20). Milestone 2 has
not been started.

## 1. Executive summary

We built a reproducible, CPU-only foundation:
* a typed decision schema;
* APEX-T, a temporal-state benchmark with formally specified semantics and doubly verified
  labels;
* a model-independent evaluation and statistics engine;
* CPU baselines;
* an experiment registry with immutable runs;
* a draft benchmark freeze;
* the research documentation.

The most important result is negative. **APEX-T v0.1 does not yet measure what H1 needs.**
A hand-written parser plus a deterministic state machine is exact on the in-distribution
development split (1.000). A naive "latest timestamp wins" probe is exact on 6 of 13
families and statistically indistinguishable from the TF-IDF+LR baseline overall. H1 must be
reframed around a pipeline control and a v0.2 benchmark (ADR-006, pending researcher
approval).

No GPU, paid API or Jev access was used or available.

## 2. Initial repository state

An unrelated NumPy logistic-regression learning project (preserved unchanged), with no APEX
code, tests or lockfile. See `research/repository-audit.md`.

## 3. Research decisions and mathematical formulation

ADR-001 to ADR-006 (`research/decisions/`). Mathematical results (`research/mathematical-
formulation.md`):
* any positive combination of NLL and Brier is strictly proper, so Brier cannot move the
  population optimum;
* Brier gradients vanish on confidently wrong predictions;
* complement penalties within one softmax are identically zero;
* valid entailment penalties leave the optimum unchanged, and invalid ones provably bias it;
* weighted vs constrained routing is equivalent only for randomized policies, so routers are
  evaluated on a budget grid;
* the optimal router escalates iff the expected benefit Δ(x) > λc, and confidence routing is
  optimal only if Δ is monotone in confidence.

## 4. Literature findings

27 arXiv records verified via the API and 5 DOIs via Crossref. Key 2026 findings (abstract
level):
* Open instruction LLMs read out through option-letter logits match Jev untuned and exceed it
  after LoRA (Geuter et al.).
* Readout-head complexity does not matter, but backbone scale does (Rastogi & Saravia).
* Typed models follow option names rather than definitions (Sun et al.).
* Reordering options grows Jev's failure set by about 27-28% (Song et al.).
* A uniform model beats every evaluated model on metamorphic coherence (Feng).

Gaps: the review is non-systematic, and full texts are unread.

## 5. Verified novelty assessment

No candidate contribution is verified as novel (`research/novelty-assessment.md`). The
semantics are event-calculus-like. The benchmark's novelty is threatened by Test of Time and
bAbI, and empirically by E008. The proposed narrower claim is listed there.

## 6. Registered hypotheses

H1-H4 in `research/preregistration.md` and `configs/hypotheses.yaml`, status **DRAFT (not
frozen)**. The H1 primary subset is the 7 discriminative families. Sample-size targets come
from tested power code: at least 1,800 primary examples in at least 150 clusters.

## 7. Benchmark protocol and freeze identifiers

`research/benchmark-protocol.md` v0.1.0-draft. `research/benchmark-freeze.json` status
**DRAFT** (31 hashed files, 5 split fingerprints), verified with `make verify-freeze`.
Development split fingerprint: `23607fa79d6b508cf2201db8f5874168ca2d8b32374a2184d74672b2e381e56c`.

## 8. Dataset schema and temporal benchmark design

Schema v1.0.0 (`apex/schemas`, `schemas/*.json`). It covers binary, categorical, ordinal and
multilabel (unnormalized) task types, soft labels, provenance, licence, annotation and
contamination metadata, with strict request isolation. APEX-T 0.1.0-dev has 13 of 15
families. Sizes: train 3,151, dev 481, calibration 532, test 1,036, ood 780. See the data card
and `research/apex-t-specification.md`.

## 9. Implemented baselines

| ID | Baseline | Implemented | Measured |
|---|---|---|---|
| B0 | uniform | yes | yes (E000) |
| B1 | answer-type prior | yes | yes (E001) |
| B2 | TF-IDF + LR conditional logit, temperature-scaled | yes | yes (E002, E010) |
| B3/B4 | open-weight letter-logit readout | yes (untested; needs torch/GPU) | BLOCKED |
| B5 | encoder | no | BLOCKED |
| B6 | Jev via OpenRouter Decisions API | yes (mock-tested) | BLOCKED |
| B7 | symbolic oracle (PRIVILEGED) | yes | yes (E007) |
| E008 | template parser + symbolic replay (text-only) | yes | yes |
| B8 | reasoning model | no | BLOCKED |
| probes | last mention, naive recency | yes | yes (E011) |

## 10. Measured baseline results (development, n = 481, single seed, exploratory)

| Model | Acc [Wilson 95%] | NLL | Brier | ECE-15 | AURC |
|---|---|---|---|---|---|
| B0 uniform | 0.185 | 1.609 | 0.800 | 0.015 | 0.838 |
| B1 prior | 0.218 | 1.568 | 0.786 | 0.012 | 0.798 |
| B2 TF-IDF+LR (temp) | 0.709 | 0.900 | 0.447 | 0.105 | 0.172 |
| B2 uncalibrated | 0.709 | 0.905 | 0.461 | 0.134 | 0.176 |
| probe last mention | 0.559 | 1.291 | 0.635 | 0.005 | 0.325 |
| probe naive recency | 0.705 | 1.018 | 0.482 | 0.056 | 0.171 |
| E008 parser + solver | 1.000 | 0.002 | 0.000 | 0.002 | 0.000 |
| B7 oracle (PRIVILEGED) | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Exact Wilson intervals are in `reports/milestone1-dev-baselines.json`.

Per-family B2 accuracy is 0.13 (conflicting) to 1.00. On the discriminative families, B2
ranges 0.13-0.76 and naive recency 0.13-0.73. Answerable vs unanswerable accuracy for B2 is
0.745 vs 0.356.

CPU latency (local model-only, warm, 200 requests): B2 p50 1.24 ms / p95 1.94 ms
(684 req/s); E008 p50 0.22 ms (4,066 req/s).

## 11. Statistical confidence intervals

Cluster bootstrap over 48 template clusters, B = 10,000. ΔAcc is the first model minus the
second.

| Comparison | ΔAcc [95% CI] | ΔNLL [95% CI] | McNemar b/c | Holm |
|---|---|---|---|---|
| B2 − B1 | +0.491 [0.432, 0.544] | −0.668 [−0.742, −0.593] | 260/24 | reject |
| E008 − B2 | +0.291 [0.248, 0.337] | −0.898 [−0.986, −0.815] | 140/0 | reject |
| naive recency − B2 | −0.004 [−0.031, 0.021] | +0.118 [0.036, 0.197] | 23/25 | not rejected |
| B2 calibrated − uncalibrated | 0.000 (identical argmax) | −0.004 [−0.018, 0.010] | 0/0 | not rejected |

Simulated cluster-bootstrap coverage was 0.94 at 48 clusters (ADR-005).

## 12. GPU and API usage

0 GPU-hours, $0 paid API. Free network use only: PyPI via pip, plus the arXiv and Crossref
metadata APIs and web search for literature.

## 13. Contamination audit (E012)

Across all 10 split pairs: 0 exact, 0 normalized, 0 structure and 0 program overlaps, and 0
MinHash near-duplicate pairs at J ≥ 0.8. Skeleton overlaps of 36-127 are expected for shallow
programs. Upstream pretraining contamination is unknown. **Disclosed:** aggregate v0.1
test/OOD label statistics were printed during construction, so v0.1 sealed splits are
designated non-confirmatory. They are also regenerable from public seeds.

## 14. Test results

Commands: `ruff check apex tests scripts` (pass), `mypy --strict` (41 files, pass), `pytest`
(**70 passed, 0 failed, 0 skipped**, about 40 s). `validate-data --include-sealed` (ok, 0
errors, 0 warnings). `verify-freeze` (OK). `export-registry` (0 verification errors).
Untested code: `open_weight.py` (no torch) and Jev live HTTP (only mocked). Mocked Jev tests
establish nothing about Jev's performance.

## 15. Adversarial reviewer findings

`research/adversarial-review.md`. Critical: R1 (template-solvable) and R2
(recency-solvable). Major: R3 (sealing), R4 (no competitive baselines), R5 (literature depth),
R6 (no independent reviewers). Round 2 scores are unchanged on novelty (2/10) and benchmark
quality (3/10).

## 16. Remaining weaknesses

See §15, `paper/limitations.md` and the claims register (C3 and C4 CONTRADICTED).

## 17. Blocked tasks

E003, E004, E005 (no GPU, no torch); E006 (no Jev credentials or spend authorization); E009
(no authorization or model choice); `uv.lock` (sandbox network); ADR-004 (model licence
verification).

## 18. Repository changes

New: `apex/` (schemas, data, baselines, evaluation, experiments, utils, CLI), `tests/`,
`configs/`, `schemas/`, `experiments/` (registry and 9 immutable run records), `research/`,
`paper/`, `reports/`, `scripts/`, `Makefile`, CI workflow, `.env.example`, and
`requirements-lock.txt`. `.gitignore`, `README.md` and `pyproject.toml` were modified. The
legacy `src/` and `cpp/` are untouched. Generated datasets are not committed.

## 19. Reproduction commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt \
  && .venv/bin/pip install --no-build-isolation --no-deps -e .
make lint typecheck test
make generate-dev-data validate-data audit-contamination verify-freeze
make evaluate-dev        # writes new run records; results should match within float tolerance
```

## 20. Acceptance audit and Milestone 2 readiness

| Gate | Status |
|---|---|
| Literature review with verified sources | **Partial**: verified metadata, abstract-level content, non-systematic |
| Jev documented without unsupported claims | Met (unknowns marked) |
| Competitive landscape | Partial |
| Novelty assessed | Met (outcome: not yet novel) |
| Formal math spec | Met |
| Hypotheses preregistered | **Partial**: DRAFT, not frozen; H1 reframing pending |
| Statistical plan | Met (draft) |
| Benchmark selection justified | Met (external candidates unverified) |
| Protocol documented and versioned | Met (draft) |
| Freeze manifest implemented | Met (status DRAFT) |
| Schema finalized + JSON Schema | Met |
| APEX-T simulator + tested ground-truth engine | Met |
| Dev dataset generated and validated | Met |
| Split isolation and contamination checks | Met |
| Sealed-test procedure documented | Met (not executed) |
| Random / majority / classical baselines measured | Met |
| Open-weight and option-scoring adapters | Implemented, not executed |
| Symbolic reference | Met |
| Jev integration per verified docs | Met (mock only) |
| External baseline results recorded or BLOCKED | Met (BLOCKED) |
| Metrics, calibration, selective, coherence, profiling, statistics validated | Met |
| Invalid responses handled consistently | Met |
| Dependency lockfile | **Partial**: pip lock, no uv.lock |
| Tests, lint and types passing | Met |
| Registry operational; raw predictions recorded | Met |
| No fabricated citations or scores; limitations documented | Met |
| No test-label leakage detected | Met within the audits (aggregate exposure disclosed) |
| Critical adversarial findings addressed | **Not met** (R1, R2 need APEX-T v0.2) |
| No unauthorized paid resources | Met |

**Milestone 2 readiness: NOT READY.** Required first:
1. Researcher decision on ADR-006 (H1 reframing).
2. APEX-T v0.2 passing the validity gate: hand parser ≤ 0.6 on the OOD grammar, and recency
   probe ≤ 0.6 on every primary family.
3. GPU and Jev authorization, so that B4 and E006 can be measured.
4. Full-text literature pass.
5. Freeze the preregistration.
