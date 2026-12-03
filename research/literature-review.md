# Literature review (Milestone 1, v0.1)

**Method.** Sources were found by web search and verified via the arXiv export API (27
records) and the Crossref API (5 DOIs) on 2026-12-03. See `arxiv-verification-log.txt` and
the `note` field in `references.bib`. For the 2026 System-One papers, claims below come
**from abstract pages only**. Full texts have not been read, so no table, number or method
detail beyond the abstract is asserted. Everything else is marked as background knowledge
whose content claims need reading of the full paper before they appear in the paper.

**Limitations.** The review is not systematic (no PRISMA-style protocol), and the search was
narrow (roughly 10 queries). Reddit and Hacker News were not reviewed. ACL Anthology and
OpenReview were not searched directly. Coverage gaps are listed in §7.

Evidence labels: **[A]** abstract-verified 2026 preprint; **[P]** peer-reviewed
(DOI-verified); **[X]** arXiv metadata verified, content from background knowledge (must be
checked against the full text before citing claims); **[V]** vendor or third-party
documentation.

## 1. Specialized decision ("System One") models

* **Jev (TypeSafe AI)** is closed-source. It returns typed probabilistic answers (choice, score,
  "noul" truth value) without text generation **[V]**. Its weights and parameter count are not
  disclosed **[V]**. The release date of 2026-09-15 comes from search-result summaries and
  needs a primary source. Our verified interface is the OpenRouter Decisions API reference,
  which is marked Alpha (see `competitive-analysis.md`).
* **Deußer et al. 2026 [A]** evaluate Jev zero-shot on 37 datasets (346,009 requests, under
  US$10) against Qwen3.8-27B and Gemma-4-E4B with exact option probabilities. Per the
  abstract, Jev beats Qwen on 27/37 datasets, and Qwen's leads fall within the bootstrap
  intervals. Jev's choice probabilities are "well calibrated" and support selective
  prediction. All models degrade on low-resource languages and rubric judgments. Code and raw
  responses are released.
* **Geuter, Cheng & Alvarez-Melis 2026 [A]** show that open instruction-tuned LLMs read out via
  option-letter logits in one forward pass *match Jev without training*: Gemma 4 31B scores 79.6
  vs Jev's 80.1 OpenDecisions Capability. A LoRA recipe adds 7.8-15.7 points. They release
  OpenDecisions (2,352 questions) and DecisionBank (261,561 decisions).
  **Implication:** the strongest cheap baseline for APEX-1 is B4 (letter-logit readout),
  optionally LoRA-tuned. Any APEX-1 architecture must beat *that*, not just Jev.
* **Rastogi & Saravia 2026 [A]** find, under a controlled protocol, that readout-head complexity
  does not matter (81.3-82.0% on Qwen3-0.6B, and a 0.5M cosine head matches a 27M joint head),
  while backbone scale does. **Implication:** this argues against investing in elaborate option
  scorers (CLAUDE.md §7 "parallel candidate scoring"). The architecture ADR must treat the head
  as a minor factor.
* **Sun et al. 2026 [A]**: typed decision models follow option *names* over bound
  definitions. With yes/no names, reassignment drops mean AUC from 93.8% to 23.2%, while the
  type-error rate stays at 0%. **Implication:** option naming is part of the protocol (frozen
  in `configs/baselines/jev.yaml`), and type validity is not decision quality.
* **Song et al. 2026 [A]**: under option reordering, Jev's accuracy moves by less than 2 pp,
  but its cumulative failure set grows by ~27-28%. Aggregate accuracy hides instability.
  **Implication:** permutation consistency must be measured per example (argmax-flip rate and
  TV distance, as implemented in `coherence.py`).
* **Feng 2026 [A]**: JevBench tests coherence with 50 metamorphic relations, without labels. A
  uniform reference model scores 89.4, *above every evaluated model*. **Implication:** H2 must
  pair coherence with accuracy and proper scores. Coherence alone is gameable.
* **Roitman 2026 [X]** is a guide to System-1 models. Abstract not read.

## 2. Probabilistic evaluation and calibration

* Proper scoring rules: Brier 1950 **[P]**; Gneiting & Raftery 2007 **[P]** (strictly proper
  scores; log score and Brier are strictly proper). This underpins using NLL and Brier as
  primary probability metrics.
* Calibration of modern networks and temperature scaling: Guo et al. 2017 **[X]**. Dirichlet
  calibration: Kull et al. 2019 **[X]**. ECE estimator bias and binning sensitivity: Kumar et
  al. 2019 **[X]**, Nixon et al. 2019 **[X]**. ECE origin: Naeini et al. 2015 **[P]**. These
  motivate treating ECE as supplementary only and fixing the binning conventions.
* Calibration under shift: Ovadia et al. 2019 **[X]**, relevant to H4.
* Option and contextual bias in LMs: Zhao et al. 2021 **[X]**; order sensitivity:
  Pezeshkpour & Hruschka 2023 **[X]**.

## 3. Selective prediction, deferral, conformal

Geifman & El-Yaniv 2017 **[X]** (risk-coverage); Mozannar & Sontag 2020 **[X]** (consistent
learning-to-defer surrogates, a candidate formulation for H3 routing as deferral to a
reasoning module); Angelopoulos & Bates 2021 **[X]** (conformal sets as an alternative
abstention mechanism).

## 4. Adaptive computation

ACT with a ponder cost (Graves 2016 **[X]**) is the direct precedent for the
λ·C<sub>π</sub>(x) objective. It also covers early exit (Teerapittayanon et al. 2017
**[X]**), sparse MoE (Shazeer et al. 2017 **[X]**) and compute-optimal test-time scaling
(Snell et al. 2024 **[X]**). **Gap to check:** routing that estimates the *benefit* of extra
computation rather than confidence, for typed decisions specifically. Not yet searched.

## 5. Temporal and state reasoning

* Event calculus (Kowalski & Sergot 1986 **[P]**) formalizes "initiates/terminates" and
  persistence by default. APEX-T's semantics (latest effective assertion, non-retroactive
  cancellation, expiry) is a restricted, discrete-time event-calculus-like system with
  source-authority tie-breaking. **This is not a novel formalism**, and the paper must say so.
* bAbI (Weston et al. 2015 **[X]**): synthetic templated tasks that were later found to be
  largely solvable. Our E008 result (a template parser scores 100%) reproduces that failure
  mode for APEX-T v0.1.
* Entity tracking in LMs (Kim & Schuster 2023 **[X]**); time-sensitive QA (TimeQA, Chen et al.
  2021 **[X]**); time-aware LMs (Dhingra et al. 2021 **[X]**); synthetic temporal reasoning
  benchmark Test of Time (Fatemi et al. 2024 **[X]**). These are the closest benchmark novelty
  threats (see `novelty-assessment.md`).

## 6. Probabilistic consistency

Consistency checks without ground truth (Fluri et al. 2023 **[X]**), and the 2026 JevBench
metamorphic suite **[A]**.

## 7. Known gaps (must close before claiming novelty)

1. Full-text reading of the six 2026 System-One papers, especially their temporal/state
   content, if any.
2. A systematic search for: neural-symbolic state tracking (e.g. dialogue state tracking,
   program-execution supervision), learned event extraction with symbolic execution,
   belief revision with source reliability, and temporal knowledge-graph completion.
3. Recent (2025-2026) temporal-reasoning benchmarks for LLMs beyond Test of Time.
4. Practitioner reports (Reddit, Hacker News) on Jev failure modes, labelled as anecdotes.
5. Verification of the "Benchmark Heaven" JevBench leaderboard (name collision with Feng 2026).
