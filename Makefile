# APEX-1 Milestone 1 commands. CPU-only; no target calls paid APIs or provisions GPUs.
PY ?= .venv/bin/python
APEX = $(PY) -m apex.cli

.PHONY: setup lint typecheck test schemas generate-dev-data validate-data audit-contamination \
        baseline-smoke evaluate-dev freeze-benchmarks verify-freeze export-registry \
        milestone-report all-checks

setup:            ## create venv and install pinned deps (pip; see README for uv status)
	python3 -m venv .venv && $(PY) -m pip install -r requirements-lock.txt && \
	$(PY) -m pip install --no-build-isolation --no-deps -e .

lint:
	$(PY) -m ruff check apex tests scripts

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest

schemas:
	$(APEX) schemas

generate-dev-data:
	$(APEX) generate-dev-data

validate-data:
	$(APEX) validate-data

audit-contamination:
	$(APEX) audit-contamination

baseline-smoke:
	$(APEX) baseline-smoke

evaluate-dev:     ## writes NEW immutable run records each time
	$(APEX) evaluate-dev

freeze-benchmarks:
	$(APEX) freeze-benchmarks

verify-freeze:
	$(APEX) verify-freeze

export-registry:
	$(APEX) export-registry

milestone-report:
	@echo "reports/MILESTONE_1_FINAL_REPORT.md is maintained by hand from verified artifacts."
	$(APEX) export-registry && $(APEX) verify-freeze

all-checks: lint typecheck test validate-data verify-freeze
