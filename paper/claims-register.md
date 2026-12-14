# Claims register

Statuses: PROPOSED · LITERATURE-SUPPORTED · EMPIRICALLY-SUPPORTED · CONTRADICTED · INCONCLUSIVE

| ID | Claim | Required evidence | Evidence available | Evidence still required | Status |
|---|---|---|---|---|---|
| C1 | Explicit temporal-state verification improves accuracy on unseen multi-update histories vs matched baselines | H1 confirmatory test | none | everything | PROPOSED |
| C2 | APEX-T labels are correct under the stated semantics | independent implementations + tests | 2 engines agree on 3,000 random programs; 5,980 examples triple-checked | mechanized proof (optional) | EMPIRICALLY-SUPPORTED (within tested space) |
| C3 | APEX-T v0.1 in-distribution requires learned reasoning | pipeline control | E008: hand parser + solver = 1.000 on dev | — | **CONTRADICTED** |
| C4 | All APEX-T families measure more than recency | shortcut probes | naive recency = 1.000 on 6/13 families (dev) | — | **CONTRADICTED** (for those 6 families) |
| C5 | Simple classical models fail on discriminative families | E002 by family | B2 0.13-0.76 on discriminative families, but no different from naive recency overall | stronger baselines | INCONCLUSIVE |
| C6 | Adding Brier to NLL cannot change the population optimum | proof | math §4 (derived) | — | LITERATURE-SUPPORTED (standard propriety argument) |
| C7 | Coherence penalties for valid constraints do not move the population optimum; invalid ones bias it | proof + experiment | math §5 (derived) | E101b | PROPOSED (math done, experiment pending) |
| C8 | Coherence-aware learning improves probability quality (H2) | ablation | none | E101 | PROPOSED |
| C9 | Learned routing improves quality per unit compute (H3) | E102 | none | everything | PROPOSED |
| C10 | Structured state generalizes OOD (H4) | E103 | none | everything | PROPOSED |
| C11 | APEX-1 is competitive with or better than Jev | E006 + external benchmarks | none (BLOCKED) | access | PROPOSED |
