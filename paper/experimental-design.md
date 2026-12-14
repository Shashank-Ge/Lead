# Experimental design (draft)

Primary: H1 on the discriminative-family subset of a newly seeded sealed test. Comparators:
the matched end-to-end model and the learned extraction + replay pipeline (mandatory control).
The hand-parser result (E008) is reported to show template solvability of v0.1.

Secondary: H2-H4 per research/preregistration.md. All neural configurations use 3 seeds.
Compute is matched for H3.

Order of work: APEX-T v0.2 → re-run E008/E011 (validity gate: hand parser ≤ 0.6 on OOD
grammar, recency probe ≤ 0.6 on every primary family) → B4/Jev baselines → APEX
development → freeze → confirmatory.
