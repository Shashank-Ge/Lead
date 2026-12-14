# Competitive analysis (v0.1)

Each cell is either sourced or **unknown**. "Abstract" means the claim is taken from the
arXiv abstract only. No value here is an independent measurement by this project.

## Verified Jev interface (OpenRouter Decisions API)

Read on 2026-12-03 from the OpenRouter API reference "Submit a decisions questions-and-answers
request". The page is marked **Alpha: the shape may change**.

* `POST https://openrouter.ai/api/alpha/decisions`, `Authorization: Bearer <key>`.
* Request: `model` (e.g. `typesafe/jev-1.13`), `state` (string, object or array),
  `questions` (a map from name to question; types `choice` with `criteria` map, `score` with
  `criteria` array, `noul` with optional true/false criteria, `box`). Optional `instructions`.
* Response: `answers[name]` of type choice (`choice`, `confidence`, `probabilities`), score,
  noul, box or `refusal` (no probabilities), plus `usage` (`input_tokens`, `output_tokens`,
  `cost`, ...).
* Other hosts (TypeSafe direct `api.typesafe.ai/v1/systemone`, AIML API, Cloudflare, Portkey)
  appear in search results but **were not verified**.

## Comparison matrix

| | Jev (TypeSafe) | Open letter-logit readout (Geuter et al. 2026) | Small-head typed models (Rastogi & Saravia 2026) | APEX-1 (planned) |
|---|---|---|---|---|
| Model type | closed "System One" decision model **[V]** | open instruction LLM + option-letter logits | backbone + small readout head | TBD (ADR-pending) |
| Parameters | not disclosed **[V]** | 4B-31B (names) | 0.6B-27B (abstract) | unknown |
| Architecture | "parallel sampler", RLCD training (vendor claims via secondary sources; **unverified**) | single forward pass, LoRA SFT | heads compared under one protocol | unknown |
| Decision types | choice, score, noul, box **[V]** | multiple choice | yes/no, choice, score | categorical, binary, ordinal, multilabel (schema) |
| Accuracy | 95-99% on IMDB/SST-2/HellaSwag/ARC; 27/37 wins vs Qwen (Deußer et al., abstract) | matches Jev on OpenDecisions untuned; +8.9 after LoRA (abstract) | 81.3-82.0% in-domain on Qwen3-0.6B (abstract) | not measured |
| Calibration | "well calibrated" (Deußer et al., abstract) | "comparable to Jev" (abstract) | unknown | not measured |
| Logical coherence | complement additivity fails broadly for evaluated open models (Feng, abstract); Jev coherence **unknown** | unknown | 81.5 coherence (their 27B model, abstract) | not measured |
| Option robustness | follows option names (Sun et al.); failure set +27-28% under reordering (Song et al.) | unknown | answer depends on question order (abstract) | to be measured (E004 design) |
| Latency / throughput | unknown (no independent measurement found) | single forward pass | 1.6x faster with joint prompting (abstract) | not measured |
| Inference cost | ~US$0.042 / M input tokens per one secondary source (**unverified**). Deußer et al. spent under US$10 on 346k requests (abstract) | self-hosted | self-hosted | not measured |
| Long context | unknown | model-dependent | unknown | APEX-T context 1-6k chars (dev) |
| Temporal-state reasoning | **unknown**: no evaluation found | unknown | unknown | target of H1 |
| Abstention | `refusal` answer type exists **[V]**; abstention quality unknown | via probabilities | unknown | selective prediction + "cannot be determined" option |
| Availability / licence | API only, proprietary | released models (licence not stated on abstract page) | unknown | private research |
| Reproducibility | closed; versioned model ids | code + data released (abstract) | unknown | full (this repo) |

## Benchmarks sharing the "JevBench" name

1. **Feng 2026 (arXiv:2611.31533)**: metamorphic coherence suite (JevBench-240, JevBench-mini).
2. **The "Benchmark Heaven" JevBench leaderboard**: 1,500 typed decisions (300 public, 1,200
   sealed), with a reported 10 s timeout rule (method v1.7). Known only from a search-result
   summary, so **UNVERIFIED**.
3. Pai & Xian (posted October 2026), an open evaluation framework with 12 slices: a
   search-result summary only, so **UNVERIFIED**, with no arXiv id confirmed.
These must never be conflated in reporting.

## Implications for APEX-1

* Beating Jev on general decision benchmarks is not a credible primary goal for a
  300-GPU-hour project. Open letter-logit models already match Jev there (Geuter et al.).
* The defensible niche is **temporal-state decisions with explicit semantics** (authority,
  cancellation, expiry, conditions), where no competitor evaluation was found. But see
  `novelty-assessment.md`: our own E008 shows that a symbolic pipeline already solves the v0.1
  benchmark.
* Jev measurement (E006) is BLOCKED until credentials and spend authorization exist.
