# Adversarial review: Milestone 1

**Disclosure.** The reviewer role was played sequentially by the same model session that built
the artifacts, not by an independent agent. That is a real independence limitation, and
these reviews should be repeated by a human or an independent agent before Milestone 2.

Scores are 1-10, internal only, and do not predict acceptance.

## Round 1 (before corrections)

| Dimension | Score | Justification |
|---|---|---|
| Novelty | 2 | Formalism is event-calculus-like. Benchmark has bAbI-style template solvability (E008 = 100%). No model contribution yet |
| Technical soundness | 6 | Semantics well-founded and dual-implemented. Labels verified 3 ways |
| Mathematical rigor | 6 | Correct propriety and duality arguments. No mechanized proofs |
| Experimental validity | 3 | Only CPU baselines. Six families shortcut-solvable. Depth confounded with family |
| Baseline strength | 3 | Strongest cheap baseline (letter-logit open LLM) and Jev not run |
| Reproducibility | 8 | Deterministic builds, hashes, immutable runs, CI. Missing uv.lock |
| Benchmark quality | 3 | See R1/R2 |
| Statistical rigor | 6 | Cluster bootstrap, Holm, power analysis. Few clusters |
| Practical significance | 3 | Unclear real-world transfer |
| Generalization | 2 | Not measured. OOD exists but is sealed and non-confirmatory |

### Findings

| ID | Severity | Finding | Evidence | Recommended correction | Blocks M1? |
|---|---|---|---|---|---|
| R1 | **Critical** | The whole H1 contribution is reproducible by conventional extraction + deterministic state machine *on v0.1 in-distribution data* | E008 = 1.000 (dev, n = 481) | Reframe H1 against a learned-pipeline control on held-out surface forms (ADR-006). Build APEX-T v0.2 to defeat hand parsers | Yes, for the "benchmark quality" gate |
| R2 | **Critical** | 6/13 families are solved by naive recency, so they do not measure the claimed capability | E011 by-family table | Primary subset restricted to discriminative families (prereg §2). v0.2 redesign | Yes, for H1 validity |
| R3 | Major | v0.1 "sealed" splits are regenerable from public seeds, and aggregate test/OOD stats were printed during construction | contamination-policy | Designate v0.1 test as non-confirmatory. Out-of-repo seed for the final test. Withhold label stats (done) | No (procedure documented) |
| R4 | Major | No competitive baseline measured (Jev, open LLM) | E003-E006, E009 BLOCKED | Obtain GPU + credentials + authorization | Yes, for the baselines gate |
| R5 | Major | Literature review is not systematic, and 2026 papers were read at abstract level only | literature-review §7 | Full-text reading and systematic search | Yes, for the "verified literature" gate |
| R6 | Major | Single-model-session "multi-agent" process, so no independent review | disclosure | Human or independent agent review | No |
| R7 | Moderate | Event depth is confounded with family, so difficulty curves are misleading | E011 | Stratify by family (done in reporting guidance) | No |
| R8 | Moderate | Templates are shared across ID splits and only 48 clusters exist | data card | v0.2 template diversity | No |
| R9 | Moderate | "Undetermined" labels are concentrated in 3 families, a possible family-level shortcut | data-validation | Balance or report separately | No |
| R10 | Minor | Temperature scaling left B2 ECE at 0.105 | E010 | Expected. Report; try Dirichlet | No |
| R11 | Minor | Classwise "balanced accuracy by option position" is not meaningful for shuffled options | runner | Label as diagnostic only (done in naming) | No |
| R12 | Minor | `uv.lock` missing | env | Generate when network allows | Yes, for "lockfile" (pip lockfile exists, so partially met) |

## Corrections made between rounds

* R3: label-derived statistics of sealed splits are withheld by the CLI. The exposure is
  disclosed, and v0.1 test is designated non-confirmatory.
* R2: preregistration (draft) restricts the primary endpoint to the 7 discriminative families.
* R1: ADR-006 proposes the reframing, and the APEX-T spec §9 lists v0.2 requirements.
  **Not implemented**: this needs a design decision by the researcher.
* R7/R11: reporting guidance added (spec §4, runner naming).
* ADR-005: cluster-bootstrap coverage simulated (0.94 at 48 clusters).

## Round 2 (after corrections)

| Dimension | Score | Change |
|---|---|---|
| Novelty | 2 | unchanged. The corrections are about honesty, not novelty |
| Technical soundness | 6 | — |
| Mathematical rigor | 6 | — |
| Experimental validity | 4 | +1: primary endpoint now targets discriminative families |
| Baseline strength | 3 | unchanged (blocked) |
| Reproducibility | 8 | — |
| Benchmark quality | 3 | unchanged until v0.2 exists |
| Statistical rigor | 7 | +1: coverage checked, power analysis tied to tested code |
| Practical significance | 3 | — |
| Generalization | 2 | — |

**Reviewer verdict:** The infrastructure is sound and unusually honest about its own failure.
As a scientific contribution it is not yet defensible. The central question, whether the
proposed architecture beats a conventional extraction + state-machine pipeline, is now posed
correctly but not answered. R1, R2, R4 and R5 remain open and block Milestone 1 completion.
