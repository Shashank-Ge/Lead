# Reproducibility checklist

- [x] Code for data generation, baselines, evaluation and statistics in repo
- [x] Deterministic data generation with recorded fingerprints (rebuild verified identical)
- [x] Pinned dependencies (pip `requirements-lock.txt`) — [ ] `uv.lock`
- [x] Seeds recorded in run manifests
- [x] Raw predictions stored per run with SHA-256 (experiments/runs)
- [x] Exact metric conventions documented (configs/evaluation.yaml)
- [x] Benchmark freeze manifest + verification command (status DRAFT)
- [x] CI for CPU checks
- [ ] Model revisions (no neural models yet)
- [ ] Hardware for GPU runs (none yet)
- [ ] Confirmatory test seed escrow procedure executed
- [ ] Independent reproduction by a second person
