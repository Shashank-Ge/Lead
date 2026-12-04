# Benchmark selection (v0.1)

**Question each benchmark must answer:** does it measure typed, calibrated decisions that
depend on evolving state? A benchmark that measures general knowledge is not evidence for
H1-H4.

| Benchmark | Measures temporal-state decisions? | Contamination risk | Decision | Status |
|---|---|---|---|---|
| APEX-T (this project) | yes, by construction, with formal labels | low within-project (audited). The generator is public | **primary** | built (dev). v0.1 has validity problems (E008 and recency shortcuts), so v0.2 is required |
| OpenDecisions (Geuter et al. 2026) | no (general typed decisions) | unknown | secondary: shows that APEX-1 does not regress general decision ability | revision and licence unverified |
| JevBench metamorphic (Feng 2026) | no (coherence) | low (label-free) | H2 coherence endpoint candidate | package and revision unverified |
| Test of Time (Fatemi et al. 2024) | partly (synthetic temporal reasoning) | moderate (public since 2024) | H4 external transfer candidate | licence unverified |
| TimeQA (Chen et al. 2021) | partly (time-sensitive QA over real text) | high (public since 2021) | H4 real-text transfer candidate | licence unverified |
| bAbI | weakly | very high | not used, except as a historical sanity check | — |
| MMLU(-Pro), GPQA, ARC, HellaSwag, WinoGrande, BoolQ, FEVER, StrategyQA, BBH | no | high | **not selected** for any hypothesis. They may be reported as general-capability sanity checks, labelled as such | — |

Before any external benchmark is used, the following must be recorded in
`configs/benchmarks.yaml` and frozen: exact revision, licence, split, number of examples,
prompt template, answer format, context construction, max input length, scoring, invalid and
retry policy, primary metric, statistics and contamination notes. None is recorded yet,
because none has been verified.
