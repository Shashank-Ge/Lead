# APEX-1 research workspace

This repository now contains two independent things:

1. **`apex/`: APEX-1 Milestone 1 research infrastructure.** This covers the typed decision
   schema, the APEX-T temporal-state benchmark generator with formally specified semantics,
   baselines, the evaluation and statistics engine, the experiment registry and the
   benchmark freeze. Status and results: `research/PROGRESS.md`. Project rules: `CLAUDE.md`.
2. **`src/`, `cpp/`: the original from-scratch logistic-regression learning project.** It is
   unchanged and documented below.

## Research console (UI)

```bash
python web/serve.py        # rebuilds web/data.js from reports/, serves and opens the browser
```

`web/index.html` is a read-only console for the whole project: milestone status, the baseline
leaderboard, accuracy by family, paired comparisons, the experiment registry, hypotheses and
claims, data-integrity checks, ADRs and open decisions. Every number is read from the repo's
own reports by `web/build_data.py` (standard library only), so it stays in sync. Re-run
`python web/build_data.py` after `make evaluate-dev export-registry`. You can also open
`web/index.html` directly.

## APEX-1 quick start (CPU only; no paid APIs, no GPU)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install --no-build-isolation --no-deps -e .
make lint typecheck test        # ruff, mypy --strict, pytest (incl. Hypothesis)
make generate-dev-data          # APEX-T 0.1.0-dev; test/ood_test go to datasets/sealed/ (gitignored)
make validate-data audit-contamination
make evaluate-dev               # CPU baselines on the development split -> experiments/runs/
make verify-freeze export-registry
```

Python 3.14 is used for the pinned environment (`requirements-lock.txt`). `uv.lock` is
**not yet generated**: `uv` could not reach PyPI from the sandbox where this was set up.

Generated datasets are **not committed**. They are regenerated deterministically, and
`research/benchmark-freeze.json` records their fingerprints.

---

# Logistic Regression From Scratch

A tiny, readable implementation of binary logistic regression built with
**NumPy only** — no `sklearn.linear_model`, no autograd, no magic. It
trains on a synthetic 10,000-sample binary classification dataset
(generated with `sklearn.datasets.make_classification`, 20 numeric
features, a bit of label noise so it isn't trivially separable).

This project exists to learn the *why* behind logistic regression, not
just to call `.fit()`. Every line of math in `src/model.py` is written
out explicitly so you can trace exactly how a prediction turns into a
gradient turns into a weight update.

**What this is not:**

- Not production code. No input validation, no serialization, no API.
- Not using any ML library for the model itself. `scikit-learn` is used
  only to load the dataset and, in `train.py`, as a reference baseline
  to sanity-check the from-scratch implementation against.

## Interactive site

The LogReg lab (`web/logreg.html`) is a live in-browser port of the training loop, the
math walkthrough, and the measured results. It is linked from the APEX-1 console below.

## Setup

Create/activate the virtual environment and install dependencies:

```powershell
# Windows cmd / PowerShell
.venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# git-bash
source .venv/Scripts/activate
pip install -r requirements.txt
```

Run the full pipeline (from the project root, once `train.py` exists):

```bash
python -m src.train
```

This loads the data, trains the from-scratch model, evaluates it,
compares it against sklearn's `LogisticRegression`, and saves plots to
`results/`. Use `--dataset titanic` to run the exact same pipeline on
real data instead:

```bash
python -m src.train --dataset synthetic   # default
python -m src.train --dataset titanic
```

## Project structure

| File | Role |
|---|---|
| `src/data.py` | Two loaders: `load_data()` (synthetic, clean, 10,000 samples) and `load_titanic_data()` (real Titanic passenger data — downloaded/cached, with missing-value imputation and one-hot encoding). Both standardize features using **train-set** mean/std only (no leakage from test data). |
| `src/model.py` | The from-scratch model: `sigmoid(z)` and `LogisticRegressionScratch`, trained with full-batch gradient descent. Exposes `.fit()`, `.predict_proba()`, `.predict(threshold=0.5)`, and records `self.loss_history`. |
| `src/metrics.py` | Evaluation from scratch: `accuracy`, `confusion_matrix`, `precision_recall_f1`, plus `plot_loss_curve` and `plot_confusion_matrix` for visualizing results. |
| `src/train.py` | Ties it all together: load data → train → evaluate → compare against sklearn's `LogisticRegression` → save plots to `results/`. Accepts `--dataset {synthetic,titanic}`. |
| `cpp/logistic_regression.cpp` | The *same* algorithm as `src/model.py`, reimplemented in C++ and exposed to Python via `pybind11`. See "The C++ rewrite" below. |
| `src/benchmark.py` | Verifies the C++ and NumPy models agree numerically, then times both. |

## The math

### 1. The linear combination

Each sample is a feature vector `x` (20 numbers). The model first
computes a single score, `z`, as a weighted sum of the features plus a
bias term:

```
z = w · x + b
```

- `w` is a learned weight vector (one weight per feature).
- `b` is a learned scalar bias (shifts the decision boundary).
- `z` can be any real number — very negative, very positive, or zero.

This is exactly linear regression's output. Logistic regression's job
is to turn that unbounded number into something that behaves like a
probability.

### 2. The sigmoid function

```
σ(z) = 1 / (1 + e^-z)
```

Sigmoid squashes *any* real-valued `z` into the open interval `(0, 1)`:

- As `z → +∞`, `σ(z) → 1` (very confident "positive class").
- As `z → -∞`, `σ(z) → 0` (very confident "negative class").
- At `z = 0`, `σ(z) = 0.5` (maximum uncertainty).

That output, `ŷ = σ(z)`, is interpreted as `P(y = 1 | x)` — the model's
estimated probability that the sample belongs to the positive class.
Thresholding it (commonly at 0.5) gives a hard 0/1 prediction.

### 3. Binary cross-entropy (log) loss

To train `w` and `b`, we need a loss function that tells us how wrong a
predicted probability `ŷ` is, given the true label `y ∈ {0, 1}`:

```
L = -(1/n) * Σ [ y*log(ŷ) + (1-y)*log(1-ŷ) ]
```

For a single sample this reduces to:

- If `y = 1`: loss is `-log(ŷ)` — small when `ŷ` is close to 1, huge as
  `ŷ → 0`.
- If `y = 0`: loss is `-log(1-ŷ)` — small when `ŷ` is close to 0, huge
  as `ŷ → 1`.

**Intuition:** this loss punishes *confident, wrong* predictions
severely (the log term explodes near 0), while barely penalizing
predictions that are mostly right. It's a much better training signal
for probabilities than something like squared error.

### 4. The gradients (why this combo is popular)

To minimize `L`, we need its derivative with respect to `w` and `b`.
Working through the chain rule — derivative of the loss w.r.t. `ŷ`,
times derivative of `ŷ = σ(z)` w.r.t. `z`, times derivative of `z`
w.r.t. `w`/`b` — almost everything cancels, leaving a remarkably clean
result:

```
dw = (1/n) * Xᵗ(ŷ - y)
db = (1/n) * Σ(ŷ - y)
```

`ŷ - y` is just the prediction error per sample. That's it — no extra
sigmoid-derivative or log-derivative terms survive. This is *why*
logistic regression + binary cross-entropy is such a standard pairing:
the sigmoid's derivative, `σ(z)(1-σ(z))`, cancels almost perfectly
against the `1/ŷ` and `1/(1-ŷ)` terms that fall out of differentiating
the log loss. The gradient ends up as simple and cheap to compute as it
would be for plain linear regression with squared error.

### 5. The update rule

Gradient descent nudges the parameters a small step in the direction
that reduces the loss, repeated for many iterations:

```
w := w - lr * dw
b := b - lr * db
```

`lr` (the learning rate) controls step size. Too large and training can
diverge or oscillate; too small and training takes forever to converge.
`src/model.py` repeats this full-batch update `n_iters` times, recording
the loss at every step in `self.loss_history` so you can plot it and
confirm it's decreasing.

## Evaluation metrics

Accuracy alone can be misleading, especially on imbalanced datasets
(e.g. if 90% of samples are benign, a model that always predicts
"benign" gets 90% accuracy while being useless). `src/metrics.py`
covers the fuller picture:

- **Accuracy** — fraction of predictions that were correct overall.
  Easy to read, but blind to *which* class the errors fall on.
- **Confusion matrix** — a 2x2 table of true positives, true negatives,
  false positives, and false negatives. Shows exactly where the model
  is making mistakes.
- **Precision** — of everything the model flagged positive, what
  fraction actually was positive. High precision means few false
  alarms.
- **Recall** — of everything that actually was positive, what fraction
  the model caught. High recall means few missed cases.
- **F1 score** — the harmonic mean of precision and recall; a single
  number that balances both, useful whenever you care about both false
  positives and false negatives (e.g. a medical diagnosis setting,
  where missing a positive case is costly).

## Real data: the Titanic dataset

`load_data()` uses `make_classification`, which is clean by construction
-- no missing values, no categorical columns. That's great for verifying
the *math* is right, but it hides the part of ML that's usually the
most work: cleaning real data. `load_titanic_data()` trains on the real
Titanic passenger dataset instead (downloaded once, cached in `data/`):

- **Missing values**: `Age` and `Embarked` have gaps, filled with the
  **train-set** median/mode (never test-set statistics, to avoid leakage).
- **Categorical columns**: `Sex` and `Embarked` are text, so they're
  one-hot encoded. The test set reuses exactly the training set's
  category columns, so an unseen category can't silently create a new
  column at test time.
- **Dropped columns**: `Name`, `Ticket`, `Cabin`, `PassengerId` are
  high-cardinality/free-text identifiers that plain logistic regression
  can't use without real feature engineering -- out of scope here.

Result: ~81% test accuracy, essentially matching sklearn's
`LogisticRegression` on the same preprocessed data -- the from-scratch
implementation holds up on real, messy data, not just synthetic data.

## The C++ rewrite

`cpp/logistic_regression.cpp` reimplements the exact same algorithm --
same sigmoid, same loss, same gradient, same update rule -- in C++,
exposed to Python as the `logistic_regression_cpp` extension module via
[pybind11](https://pybind11.readthedocs.io/).

**Building it (Windows + MSVC):**

```bash
.venv\Scripts\python.exe -m pip install pybind11
cmd /c build_cpp.bat
```

`build_cpp.bat` calls `vcvarsall.bat` to set up the MSVC environment,
then runs `setup.py build_ext --inplace`. (If `setuptools` can't
auto-detect your MSVC install, `DISTUTILS_USE_SDK=1` in the script tells
it to trust the environment `vcvarsall.bat` already configured, instead
of re-detecting it.)

**Benchmarking it against the NumPy version:**

```bash
python -m src.benchmark
```

This trains both models on identical data with identical hyperparameters
and checks they land on the same weights to within floating-point
precision (differences around `1e-15`), then times both.

**The result is the actual lesson here: the hand-written C++ loop is
*not* faster than NumPy.** On this project's data (8,000 samples, 20
features), plain NumPy consistently beat the naive C++ triple-loop. The
reason: NumPy's `X @ w` doesn't run a Python loop at all -- it dispatches
to a BLAS library (`scipy-openblas` here), which is multi-threaded and
hand-tuned, often in assembly, to use the CPU's SIMD vector instructions.
A straightforward C++ loop, even compiled with `/O2`, doesn't get any of
that for free. To actually beat NumPy you'd need to vectorize explicitly
(SIMD intrinsics, OpenMP, or a library like Eigen/BLAS) -- "I wrote it in
C++" is not, by itself, "I wrote it fast."

## Suggested next steps for learning

Natural extensions once this clicks:

- **Multi-class classification** via softmax regression (generalizing
  sigmoid + BCE to K classes with cross-entropy).
- **L2 regularization** — add `λ‖w‖²` to the loss to discourage large
  weights and reduce overfitting; see how it changes the gradient.
- **Mini-batch / stochastic gradient descent** — replace full-batch
  updates with smaller batches and observe the noisier but faster
  convergence.
- **Compare learning rates** — plot loss curves for several `lr` values
  to see divergence, slow convergence, and the "sweet spot" firsthand.
- **A from-scratch decision tree** or a **small neural network** (one
  hidden layer, manual backprop) as the next from-scratch project.
- **Actually beat NumPy in C++**: add OpenMP pragmas to parallelize the
  per-sample loops, or rewrite the matrix-vector product with Eigen
  (which itself uses SIMD), and re-run `src/benchmark.py` to see how
  much of the gap that closes.
