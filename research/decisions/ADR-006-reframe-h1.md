# ADR-006: Reframing H1 around the pipeline control (PROPOSED)

## Problem
E008: a hand-written parser plus the symbolic engine is 100% accurate on APEX-T v0.1
in-distribution. A learned "temporal-state verifier" cannot add value there, and beating an
end-to-end model would only show that the model fails at what a parser already solves.

## Research context
Novelty assessment N2/N3; adversarial review R1.

## Alternatives
(a) Keep H1 unchanged; (b) restrict H1 to OOD/paraphrased surface forms and require beating
the *learned* extraction pipeline; (c) drop H1 and pivot to calibration/abstention under
undeterminability (N4); (d) move to real-text sources.

## Mathematical considerations
None new.

## Supporting evidence
E008 = 1.000 on dev. The naive-recency probe ties B2 (ΔAcc -0.004, CI [-0.031, 0.021]).

## Counterarguments
(b) makes the result depend on surface-form diversity that we generate ourselves, which
risks moving goalposts. Mitigation: freeze the v0.2 grammar and the OOD design before any
APEX training.

## Computational implications
(b) and (d) need the extraction model trained (GPU).

## Selected approach
**Proposed: (b) + (d) as H4 transfer.** Requires researcher approval before preregistration
is frozen.

## Validation experiment
E008 re-run on APEX-T v0.2 (target: hand parser ≤ 60% on OOD grammar), then A13.

## Known limitations
—

## Conditions for reconsideration
If v0.2 cannot defeat hand parsers without becoming unnatural, consider (c).
