# ADR-001: Repository layout and environment

## Problem
The existing repo is an unrelated logistic-regression learning project. APEX-1 needs a
reproducible, typed, testable Python package.

## Research context
CLAUDE.md §19-21: prefer uv, pinned versions, optional GPU dependencies.

## Alternatives
(a) Replace the repo contents; (b) add `apex/` alongside the legacy `src/`; (c) move the
legacy code into `legacy/`.

## Mathematical considerations
None.

## Supporting evidence
The legacy code is not reusable as a baseline (binary-only, unvalidated). See
`repository-audit.md`.

## Counterarguments
Mixing projects in one repo is confusing. (c) is cleaner but is a move the researcher did not
request.

## Computational implications
None.

## Selected approach
(b): `apex/` is a separate package, and the legacy code is untouched. Python 3.14 venv with a
pip lockfile (`requirements-lock.txt`). The GPU stack is an optional `neural` extra.

## Validation experiment
A clean `make setup test` in CI.

## Known limitations
No `uv.lock`: uv could not reach PyPI from the sandbox. Python 3.14 may lack GPU wheels; the
`.python-version` pin may need to drop to 3.12 for Milestone 2.

## Conditions for reconsideration
GPU stack incompatibility, or a researcher request to move the legacy code.
