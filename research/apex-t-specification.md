# APEX-T specification (v0.1.0-dev)

## 1. Purpose

APEX-T isolates **temporal-state reasoning for typed decisions**: what a field's value is at
time *t*, given records that may be out of order, cancelled, temporary, conditional,
contradictory, stale or missing. Text-generation quality is irrelevant: answers are
categorical over 5 options.

## 2. Semantics

Formal definition: `research/mathematical-formulation.md` §3. Reference implementations:
`apex/data/state_machine.py` (declarative, the label source) and
`apex/data/reference_replay.py` (operational, independent). Their agreement is
property-tested. Every build additionally checks the generator's *intended* answer against
both engines and aborts on any mismatch, so no example is silently dropped.

## 3. Scenario families

| # | Family | Semantics exercised | v0.1 status | Naive-recency dev acc. |
|---|---|---|---|---|
| 1 | property_overwrite | latest effective assertion | implemented | 1.00 (**non-discriminative**) |
| 2 | multi_entity | entity binding under interleaving | implemented | 1.00 (**non-discriminative**) |
| 3 | out_of_order | effective time ≠ listing order | implemented | 1.00 (**non-discriminative**) |
| 4 | stale_summary | lower-authority snapshot listed last | implemented | 1.00 (**non-discriminative**) |
| 5 | conditional_update | condition evaluated just before τ | implemented | 0.65 |
| 6 | dependent_updates | condition chains, depth 2-3 | implemented | 0.54 |
| 7 | cancellation | non-retroactive voiding | implemented | 0.68 |
| 8 | temporary_expiry | half-open validity | implemented | 0.37 |
| 9 | conflicting_observations | authority tie-break / CONFLICT → undetermined | implemented | 0.13 |
| 10 | missing_information | UNKNOWN → undetermined | implemented | 1.00 (**non-discriminative**) |
| 11 | cross_document | multiple sources with different authority | implemented | 0.73 |
| 12 | entity_identity_ambiguity | aliases / coreference | **not implemented** | — |
| 13 | point_in_time (temporal interval) | query at a past time | implemented | 0.38 |
| 14 | distractor_heavy | many irrelevant records | implemented | 1.00 (**non-discriminative**) |
| 15 | concurrent_partial_order | incomparable events | **not implemented** (CONFLICT covers only equal timestamps) | — |

Why missing_information is non-discriminative: when the queried key is never set, no line
matches entity and property, and the probe answers "undetermined" by default. The undetermined
answers are concentrated in families 9, 10 and 13 (`reports/data-validation.json`), which is a
family-level label imbalance.

## 4. Difficulty controls

`depths` {1, 2, 4, 8} (ID) and {16, 32} (OOD); `distractors` {0, 2, 4, 8} and {8, 16};
`entities` {2, 3, 4}; `dependency_depths` {1, 2, 3} and {3, 4}. Reported per example:
event_depth, total_events, distractor_count, entity_count, property_count, dependency_depth,
order_inversions, context_chars and source_count. Context length is a *consequence* of these
parameters and is reported, not controlled. Depth 64 is not generated in v0.1.

**Known confound:** event_depth interacts with family (e.g. conflicting families have a
different depth mix), so dev accuracy is not monotone in depth. Difficulty analyses must
stratify by family.

## 5. Surface realization

A fixed rules preamble, documents grouped by source, and template set A (in-distribution, 2-3
variants per event kind) or B (held-out paraphrases, OOD only). Reference codes are random
(`U-#####`), so they carry no order information.

**v0.1 validity failure:** template set A is regular enough that a hand-written parser plus the
replay engine is exact (E008 = 100%). APEX-T v0.1 in-distribution therefore measures nothing a
symbolic pipeline cannot do perfectly.

## 6. Splits

Group split by `structure_hash` (the program up to renaming and monotone re-timing) with
keyed hashing: train 60%, development 10%, calibration 10%, test 20% (per mille buckets). OOD
is a separate pool (template set B, deeper and more distracted) assigned entirely to ood_test.
v0.1-dev sizes: train 3,151, dev 481, calibration 532, test 1,036, ood_test 780.

The intended final test is about 5,000 examples, with at least 1,800 in the primary subset
(see preregistration §2). It is generated from an out-of-repo seed (see §8).

## 7. Quality checks (implemented and tested)

Deterministic generation (fingerprint equality); property-based engine agreement; semantic
round trip (text → parse → solve = gold → solve); option-permutation invariance of the gold
answer; answer-position χ² (dev p = 0.88); exact, normalized, MinHash, structure and skeleton
duplicate audits; request-isolation checks; and schema validation.

## 8. Sealed-test procedure

1. The researcher creates `APEX_T_TEST_SEED` offline (never committed) and a test config
   that differs from the dev config only in pool seed and size.
2. Build on a separate checkout and write `datasets/sealed/` (gitignored).
3. Commit only the split fingerprints (full and model-visible) to the freeze file, with
   status FROZEN.
4. Restrict access to the sealed files. Evaluation uses `allow_sealed=True` only in
   confirmatory runs recorded in the registry.
5. After publication, release the seed so that third parties can reproduce.

## 9. v0.2 design requirements (from Milestone 1 findings)

* Make every primary family discriminative against naive recency and last mention. For
  example, put stale summaries at *later* listed timestamps but earlier effective times, and
  add cancellations whose lines mention the value.
* Break template solvability: add LLM-free paraphrase grammars with compositional variation
  (generated, still deterministic), noise and typos, and implement families 12 and 15. The
  pipeline control should then require *learned* extraction.
* Balance undetermined labels across families, or report them separately.
* Add multi-outcome undeterminability (UNKNOWN / CONFLICT / INDETERMINATE) as an optional
  answer space.
