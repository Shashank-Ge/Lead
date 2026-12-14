# ADR-004: Open-weight baseline model selection (OPEN)

## Problem
Choose 1-3 open models (0.5B-4B, plus one larger reference if budget allows) for B3/B4.

## Research context
Geuter et al. 2026: letter-logit readout of open instruction models matches Jev. Rastogi &
Saravia 2026: backbone scale dominates head design.

## Alternatives
Qwen3-family small models (0.6B/4B are named in Rastogi & Saravia), Gemma-family models
(named in Geuter et al.), and others. **Licences, exact revisions and single-token letter
compatibility are unverified.**

## Mathematical considerations
Letter-logit probabilities are not calibrated (E010 must apply).

## Supporting evidence
None measured.

## Counterarguments
Small models may be at floor on APEX-T, which would make comparisons uninformative.

## Computational implications
About 2-5 GPU-h for dev inference (compute-plan §4).

## Selected approach
**Pending.** Blocked by BLK-1 (no GPU) and by licence verification.

## Validation experiment
E003/E004 on dev, with a permutation-bias analysis.

## Known limitations
—

## Conditions for reconsideration
—
