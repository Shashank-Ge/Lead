# Novelty assessment (v0.1, provisional)

Status labels: PROPOSED / LITERATURE-THREATENED / EMPIRICALLY-THREATENED.

| # | Candidate contribution | Prior work that threatens it | Our own evidence | Status |
|---|---|---|---|---|
| N1 | Formal temporal-state semantics (latest effective assertion, non-retroactive cancellation, expiry, conditional updates, source authority) | Event calculus (Kowalski & Sergot 1986); belief revision; event sourcing practice | Implemented as a restricted, discrete-time, event-calculus-like system | **Not novel as a formalism.** It is an engineering specification. |
| N2 | APEX-T synthetic benchmark | bAbI (2015), Test of Time (2024), entity-tracking evaluations (2023) | E008: template parser + solver = 100% in-distribution. Naive recency = 100% on 6/13 families | **EMPIRICALLY-THREATENED.** v0.1 is not yet a valid discriminative benchmark. Any novelty would be in (a) controlled factorization of authority, cancellation, expiry and conditions, (b) held-out surface forms, (c) decision-model (typed, calibrated) evaluation. Each needs comparison with Test of Time's design (full text not read). |
| N3 | "Verified temporal state" improving decision accuracy (H1) | Neuro-symbolic extraction + execution pipelines (long-standing); tool use / program execution with LMs | E008 shows that a *non-learned* pipeline is exact on in-distribution data | **EMPIRICALLY-THREATENED.** The contribution must be framed against the pipeline control. A learned extractor is only interesting where hand parsers fail (paraphrase, noise, natural text) **and** if it beats the end-to-end model there. |
| N4 | Calibrated typed decisions with a "cannot be determined" outcome tied to formal undeterminability (conflict, unknown, indeterminate) | Selective prediction, abstention, conformal sets | none yet | PROPOSED. Plausibly novel in combination; requires a search on "unanswerable" calibration (e.g. SQuAD 2.0-style unanswerability) |
| N5 | Benefit-estimating router for typed decisions (H3) | ACT, early exit, learning to defer, test-time compute scaling | none | PROPOSED. Weakly novel; deferral literature is extensive |
| N6 | Coherence-aware training (H2) | JevBench (2026) metamorphic relations; consistency checks (2023); constraint-based learning | none | PROPOSED. Feng 2026 shows that the coherence metric alone is gameable |

## Honest summary

Today, no component listed in CLAUDE.md is a verified novel contribution. The most defensible
direction after Milestone 1 is a narrower claim:

> *Typed decision models (Jev-class and open letter-logit models) fail on decisions that require
> formally specified temporal-state semantics; we provide a controlled benchmark that separates
> recency, authority, cancellation, expiry and conditional dependence, and show which of these
> a learned-extraction + verified-execution approach fixes, at what cost, relative to an
> end-to-end model and to a hand-built pipeline.*

This is falsifiable and measured against the right controls. It may still be judged
incremental. Before Milestone 2, the closing literature gaps in `literature-review.md` §7 must
be addressed.
