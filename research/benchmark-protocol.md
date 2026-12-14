# Benchmark protocol v0.1.0-draft

Frozen artifacts are listed in `research/benchmark-freeze.json` (status **DRAFT**). Verify
with `make verify-freeze`.

## 1. Model-visible input

Each adapter receives `DecisionRequest` = {opaque `request_id`, `input`}. `input` contains
`task_type`, `state` (rules preamble plus documents), `question` and `options` (id, text). It
excludes targets, family, split, hashes, difficulty, seeds and program. This is enforced by
`check_request_isolation` and the `test_request_has_no_target_or_metadata` test.

The rules preamble is identical for every APEX-T example. It states the semantics, so that
models are not penalized for unstated conventions.

## 2. Answer format

Each response is a probability for every option id (categorical: it must sum to 1 within
1e-6). APEX-T has K = 5 options: 4 values plus "Cannot be determined from the records".
The undetermined option is always present, and positions are shuffled.

## 3. Metric conventions

See `configs/evaluation.yaml` and the module docstrings in `apex/evaluation/`. Summary:
* natural-log NLL with clip at 1e-12 (the clipped count is reported);
* unnormalized multiclass Brier in [0, 2];
* ECE with 15 equal-width right-closed bins, plus adaptive and classwise variants, as
  supplementary diagnostics only;
* argmax ties go to the lowest index;
* AURC uses max-probability confidence.

## 4. Invalid responses, retries, timeouts

* Invalid, timeout, error and refusal responses are scored as incorrect, contribute the
  uniform distribution, and get selective score 0. **Never excluded.**
* The runner does no retries. Adapter retry policies are fixed in config. Jev: 2 retries on
  429/5xx/network errors only, 10 s timeout (provisional).
* An adapter crash becomes an ERROR record.

## 5. Splits and access

* train: fitting. calibration: post-hoc calibrators only. development: model selection and
  exploratory analysis.
* test / ood_test: confirmatory only. `run_predictions` refuses them unless
  `allow_sealed=True`. Label-derived statistics of sealed splits are withheld from reports.
* **Caveat:** the repository is public, and the v0.1 generator and seeds are committed, so
  the v0.1 sealed splits are *procedurally* sealed, not secret. The confirmatory test set will
  be generated from a seed held outside the repository. Only its fingerprint is committed.

## 6. Fairness rules

* Equal model-visible information for all text-only systems. Privileged systems (B7) are
  labelled `PRIVILEGED` and never ranked with text-only models.
* For each system, record the prompt template, model id and revision, precision,
  quantization, hardware, batch size, concurrency, timeout, retries and context limit.
* Hosted-API latency (network-inclusive) is reported separately from local model-only latency.
* A reasoning baseline's inference budget is fixed and reported.

## 7. Statistics

Paired cluster bootstrap (B = 10,000, clusters = template id), exact McNemar as sensitivity,
Holm across the confirmatory family, Wilson intervals for single proportions, and three seeds
for neural models.

## 8. Change log

| Version | Date | Change | Reason |
|---|---|---|---|
| 0.1.0-draft | 2026-12-03 | initial | — |
