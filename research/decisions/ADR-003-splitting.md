# ADR-003: Structure-group splitting and OOD design

## Problem
Row-level random splits leak identical reasoning problems across splits.

## Research context
CLAUDE.md §14; the contamination policy.

## Alternatives
Split by (a) row; (b) family; (c) `structure_hash` (renaming- and re-timing-invariant);
(d) coarse skeleton (queried-key events only).

## Mathematical considerations
Structure equality is an equivalence relation, and the keyed hash assigns whole classes.

## Supporting evidence
E012: 0 cross-split structure overlaps.

## Counterarguments
(c) still shares shallow skeletons (36-127 overlaps per pair). (d) would starve test of
shallow families. (b) would make in-distribution evaluation impossible per family.

## Computational implications
None.

## Selected approach
(c) for ID splits. OOD as a separate pool with held-out templates and deeper histories.

## Validation experiment
`check_split_isolation`; E012.

## Known limitations
Skeleton sharing; templates shared across ID splits; public seeds.

## Conditions for reconsideration
If dev-test gaps suggest skeleton memorization, move to (d) for the primary subset.
