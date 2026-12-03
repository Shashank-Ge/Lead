# Repository audit — Milestone 1, Phase 0

**Date:** 2026-12-03
**Auditor:** Claude Code (Opus 5.5), one session. No independent subagents were used for this phase.

## 1. Initial state

| Item | Observation |
|---|---|
| Branch | `master`, one commit `c35d7c2` ("Initial commit: from-scratch logistic regression learning project") |
| Working tree | Clean except untracked `CLAUDE.md` and `prompts/stage1.md` (the project constitution and Milestone 1 brief) |
| Tracked content | `src/{data,model,metrics,train,benchmark}.py`, `cpp/logistic_regression.cpp`, `setup.py` (pybind11 extension), `build_cpp.bat` (Windows/MSVC), `requirements.txt` (numpy, matplotlib, scikit-learn, pandas, unpinned), `README.md` |
| APEX-1 code | **None.** There is no schema, simulator, baseline, evaluation engine, registry, research document or test suite. |
| Tests / CI / lint config | None |
| Lockfile | None. `requirements.txt` is unpinned. |

### Existing components and their reuse value

| Component | Reusable for APEX-1? | Notes |
|---|---|---|
| `src/model.py` (NumPy binary logistic regression, full-batch GD) | **Not as a baseline.** | It is binary-only, unregularized and has no input validation. B2 needs multinomial, regularized and calibrated LR over text features, so scikit-learn's `LogisticRegression` is the appropriate, well-tested choice. The module is kept untouched as a learning artifact. |
| `src/metrics.py` (accuracy, confusion matrix, P/R/F1) | No | Binary-only. APEX-1 needs multiclass, probabilistic, selective and statistical metrics with documented conventions. |
| `src/data.py` (Titanic download) | No | Irrelevant to the decision benchmark. It downloads data from a third-party GitHub URL at runtime. |
| `cpp/`, `setup.py`, `build_cpp.bat` | No | Windows/MSVC-specific. `setup.py` stays at the root; its build backend is independent of the APEX package, which uses `pyproject.toml` with hatchling. |

**Decision:** preserve the existing learning project in place (no deletions or moves). Add the APEX-1 package as a separate top-level `apex/` package. If the researcher wants the repository to be APEX-only, the legacy project can be moved to `legacy/` in a later, separately reviewed commit.

## 2. Environment

| Resource | Finding |
|---|---|
| OS | Linux 6.8 (GitHub Codespace, Azure) |
| CPU / RAM / disk | 4 vCPU, 15 GiB RAM, ~18 GiB free |
| GPU | **None** (`nvidia-smi` absent) |
| Python | 3.14.2 (default), 3.14.7 (conda), 3.12.3 (system) |
| Package manager | `uv` was absent. It was installed via `pip install uv` (0.13.12, free). |
| Pre-installed libs | numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2, PyYAML 6.0.3. No pydantic, pytest, hypothesis or torch. |
| Cloud configuration | None found (no `~/.aws`, no `~/.config/gcloud`) |
| Paid API credentials | None for Jev or any LLM provider. Only codespace and GitHub tokens are present in the environment; they are not used by this project and must never be logged. |

## 3. Blockers

| ID | Blocker | Impact |
|---|---|---|
| BLK-1 | No GPU | B3, B4, B5 and B8 open-weight/encoder baselines cannot be *measured*. Adapters can be implemented and tested with tiny CPU models only if the weights download is approved. |
| BLK-2 | No Jev credentials or verified API documentation in the repo | B6 measurements are BLOCKED. The adapter is limited to what the public documentation verifies. |
| BLK-3 | No paid-API authorization | No LLM-based extraction (B8 baseline) or reasoning-model runs |
| BLK-4 | Literature claims require web verification | Any citation not verified against a primary source in-session must be marked `UNVERIFIED` |

## 4. Sensitive files

- Never commit: `.env`, any `*credentials*`, `artifacts/`, sealed test labels (`datasets/sealed/`), model checkpoints, large generated datasets.
- `.gitignore` will be extended accordingly. `.env.example` will contain variable names only.

## 5. Implementation assumptions (reversible)

1. **Python 3.12** is pinned for the APEX environment (`.python-version`). Rationale: it has the broadest wheel availability for the future PyTorch/transformers stack. Python 3.14 is the system default, but GPU-stack wheels may lag behind it.
2. **uv** handles dependency locking (`uv.lock`).
3. The GPU stack (torch, transformers) goes in an **optional** dependency group so that all Milestone 1 CPU work installs without it.
4. The project name is centralized in `configs/project.yaml` and read via `apex.utils.project`.

## 6. Recommended changes (being executed)

See `research/PROGRESS.md` for the dependency-ordered task plan and its status.
