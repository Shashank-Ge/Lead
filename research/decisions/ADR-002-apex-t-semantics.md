# ADR-002: APEX-T semantics and dual implementation for labels

## Problem
Ground truth must come from deterministic execution of a formally specified state machine,
not from an LLM.

## Research context
Event calculus (Kowalski & Sergot 1986) gives persistence-by-default semantics. bAbI shows
the risks of synthetic generators.

## Alternatives
(a) Imperative simulator only; (b) declarative definition only; (c) declarative definition +
independent operational replay + generator intent, all cross-checked; (d) a Datalog/ASP
encoding.

## Mathematical considerations
Three-valued condition applicability; non-retroactive cancellation; half-open expiry;
lexicographic (time, authority) precedence; well-foundedness via strictly earlier condition
evaluation (math §3).

## Supporting evidence
3,000 Hypothesis cases with full agreement, a coverage test showing every outcome class is
reached, 15 hand-specified cases, and every one of 5,980 built examples checked against the
generator's intent.

## Counterarguments
Both engines share the data types and were written by the same author, so they may share
misconceptions about the *specification*. (d) would give a third, more independent check.

## Computational implications
Negligible: about 1 ms per example.

## Selected approach
(c).

## Validation experiment
`tests/data/test_differential.py`, `test_state_machine.py` and the build-time checks.

## Known limitations
No mechanized proof. Families 12 and 15 are not implemented. Event time and effective time
are not separated.

## Conditions for reconsideration
Any disagreement found; adding probabilistic (belief-state) semantics.
