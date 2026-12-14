# Ablation plan (Milestone 2+; nothing here has been run)

Each ablation changes one factor, keeps compute matched where relevant, uses 3 seeds, and
evaluates on development first. Sealed splits are used only in the confirmatory phase.

| ID | Factor | Arms | Primary metric | Hypothesis |
|---|---|---|---|---|
| A1 | readout | letter logits vs learned option scorer vs cosine head | acc, NLL | (Rastogi & Saravia 2026 predict no difference) |
| A2 | backbone tuning | frozen vs LoRA vs full fine-tune | acc, NLL | — |
| A3 | objective | NLL vs Brier vs NLL+Brier | NLL, Brier, acc | H2. Population optimum is unchanged (math §4) |
| A4 | labels | hard vs soft (soft only where a generative model justifies it) | NLL | — |
| A5 | coherence regularizer | off vs on (valid relations) vs on (deliberately invalid relation) | NLL, coherence pass | H2, math §5 |
| A6 | temporal verifier | none vs verifier | acc on discriminative families | H1 |
| A7 | state source | gold events (privileged) vs extracted events | acc | isolates extraction error |
| A8 | provenance / authority | with vs without source tracking | acc on cross_document / conflicting | H1 |
| A9 | compute | fast-only vs always-reason | acc vs cost | H3 |
| A10 | routing | random vs entropy vs learned benefit vs oracle at matched budget | Pareto frontier | H3 |
| A11 | calibration | uncalibrated vs temperature vs Dirichlet (calibration split) | NLL, ECE | — |
| A12 | option order | fixed vs cyclic permutation averaging | flip rate, acc | E004 |
| A13 | pipeline control | learned extraction + replay vs APEX end-to-end | acc on OOD surface forms | H1 (decisive) |
