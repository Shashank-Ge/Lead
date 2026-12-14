# Preregistration: APEX-1 hypotheses (DRAFT v0.1)

**Status: DRAFT, not frozen.** It will be frozen (dated, hashed in the benchmark freeze)
before any evaluation on a sealed split. No sealed-split label has been used for any decision
in this document. Machine-readable mirror: `configs/hypotheses.yaml`.

The confirmatory family is {H1, H2, H3, H4}. Familywise α = 0.05 with Holm. Everything not
listed here is exploratory and will be labelled as such.

## 1. Data used to design this document

Only `development` (n = 481) results from exploratory runs E000-E011
(`reports/milestone1-dev-baselines.json`), plus synthetic power simulations.

## 2. H1 (primary): verified temporal-state reasoning

**Population.** APEX-T sealed test, restricted to **DISCRIMINATIVE_FAMILIES** = {cancellation,
conditional_update, dependent_updates, temporary_expiry, conflicting_observations,
point_in_time, cross_document}. These are the families where the naive-recency probe scores
below 0.90 on development (observed: 0.13-0.73). This subset was chosen on development data
only. The other six families are reported as secondary.

**Endpoint.** Full-coverage accuracy. Invalid, timeout and refusal outcomes count as
incorrect, and no example is excluded.

**Comparators.**
1. *Primary:* the matched end-to-end model. It has the same backbone, training data and
   training compute as APEX, but no explicit state/verifier module.
2. *Pipeline control (mandatory, reported in the same table):* learned text-to-event
   extraction plus the symbolic replay engine. On template set A, the hand-written version
   (E008) scores 100%. **If APEX does not beat the learned pipeline on OOD surface forms, H1's
   architectural claim is not supported, even if it beats comparator 1.**

$\Delta_T = A_{\rm APEX}-A_{\rm comparator}$, with $H_0:\Delta_T\le0$ against $H_1:\Delta_T>0$.

**Minimum meaningful effect.** 0.05 absolute (provisional). This is a planning value, not
evidence-based. It is revisited after the Milestone 2 development experiments, but **before**
freezing.

**Test.** One-sided cluster bootstrap with B = 10,000 resamples, clusters = surface template
id. Percentile 95% CI. Secondary: exact McNemar (assumes independence, so it is reported as a
sensitivity analysis).

**Sample size.** With paired discordance $d$, design effect $1+(m-1)\rho$, one-sided α = 0.025
and power 0.8, computed with `required_n_paired_accuracy` (tested):

| discordance | ICC | cluster m | n required |
|---|---|---|---|
| 0.15 | 0 | 1 | 464 |
| 0.20 | 0 | 1 | 621 |
| 0.20 | 0.05 | 10 | 900 |
| 0.20 | 0.10 | 10 | 1,179 |
| 0.30 | 0.10 | 10 | 1,775 |

Monte Carlo check (`simulate_power`, 200 simulations): n = 1,000 independent examples with
d = 0.2 gives power 0.945. 150 clusters × 10 with ICC 0.05 gives power 0.99. **Plan:** at
least 1,800 primary-subset examples in at least 150 template clusters. The observed
development discordance for B2 vs naive recency was 48/481 ≈ 0.10, but the discordance
between learned models with and without a verifier is unknown. The upper row is the
conservative target.

**Success.** Holm-adjusted p < 0.05 **and** CI lower bound > 0 **and** point estimate ≥ 0.05.
**Failure.** The CI includes 0, or its upper bound is below 0.05. Either outcome is reported
as-is.

## 3. H2 (secondary): coherence-aware learning

Endpoints: development-chosen, frozen before test. ΔNLL and ΔBrier (cluster bootstrap),
coherence pass rate at tol = 0.05 over relation instances whose assumptions hold, and an
accuracy non-inferiority margin of 0.01. Coherence improvement without NLL/Brier improvement
is reported as **not supporting** H2 (cf. the uniform predictor).

## 4. H3 (secondary): adaptive computation

Accuracy at matched mean compute, evaluated on a budget grid of {10, 25, 50, 75}% escalation
rate. Comparators: fast-only, always-reason, entropy threshold, random routing at the same
rate, and learned benefit routing. The oracle router is reported as an upper bound. Compute
is measured in FLOPs proxy and wall-clock (local), never hosted-API latency.

## 5. H4 (secondary): distribution shift

Accuracy on sealed `ood_test` (template set B, depth 16-32, distractors 8-16) and the gap to
in-distribution. Multilingual inputs are **not** in v0.1 and are therefore not tested.

## 6. Analysis rules

* Three training seeds per neural configuration. Seed-level means with t-intervals are
  reported alongside example-level bootstrap.
* No hyperparameter, prompt or architecture decision may use test or ood_test.
* Any deviation is logged in §7 with date and reason.

## 7. Deviation log

(empty)
