# Contamination and leakage policy (v0.1)

## Within-project leakage: controls

| Risk | Control | Verified by |
|---|---|---|
| Train/eval overlap of the same reasoning problem | group split by `structure_hash` | `check_split_isolation`; E012 structure overlap = 0 |
| Exact or re-numbered duplicates | exact and digit-normalized hashes | E012: 0 |
| Near duplicates | MinHash (128 permutations, 5-shingles, digits masked, preamble removed), J ≥ 0.8, exact verification of candidates | E012: 0 cross pairs (samples of at most 1,500 per split); detector sanity test |
| Shared event skeletons (shallow programs) | reported, not prevented | E012 skeleton overlaps of 36-127 per split pair. Expected for depth-1/2 programs, and a known limitation |
| Template leakage | in-distribution splits *share* template set A by design. OOD uses held-out set B | the OOD gap measures template dependence |
| Answer and metadata leakage to models | `DecisionRequest` carries only the input and an opaque id | tests; `check_request_isolation` |
| Fitting on eval labels | `guard_fit_data` restricts fit to train and calibrators to calibration | tests |
| Evaluating on sealed splits during development | runner refuses test/ood_test without `allow_sealed` | test |
| Label statistics of sealed splits in reports | withheld by the CLI | `reports/data-validation.json` |
| Cached predictions reused across versions | run records are immutable and keyed by config hash and dataset fingerprint | manifest |

## Disclosed exposure during Milestone 1

During construction (before the withholding fix), the session printed aggregate
undetermined rates and answer-position counts for the v0.1 test and ood_test splits to the
terminal. No per-example labels were viewed, and no decision was based on them. Because v0.1
sealed splits are public-regenerable anyway (§Limitations), they are designated **non-
confirmatory**. Confirmatory evaluation uses a newly seeded test set.

## Upstream (pretraining) contamination

For third-party models (Jev, open-weight LLMs), contamination of their training corpora is
**unknown and unauditable**. APEX-T is freshly generated, which reduces but does not remove
risk, because the generator and templates are public. Mitigations: a secret confirmatory seed,
the held-out template set, and a v0.2 paraphrase grammar.

## Limitations

* The repository is public. Anyone can regenerate v0.1 test and OOD splits from committed
  seeds.
* LSH recall below 1 near the threshold, plus sampling, means near-duplicate counts are lower
  bounds.
* Semantic (embedding) similarity is not used, to avoid an embedding-model dependency and its
  false-positive behaviour. It may be revisited for real-text benchmarks.
