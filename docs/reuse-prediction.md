# Reuse prediction plumbing

Run from the harness repository after building the C++ targets:

```sh
.venv/bin/python -m vector_cache_harness.train_reuse \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --workloads data/workloads/sift1m-pilot-seed0 \
  --output results/task7-plumbing
```

The output directory must be new. Index/workload paths and the two JSON configs are replaceable; no dataset names or vector dimensions enter the predictor.

1. C++ exports causal features from each frozen trace. Python independently checks every row.
2. Python creates future-reuse labels separately. Split tails without a full horizon are excluded.
3. Train-only scaling and logistic regression fit history-only and history-plus-IVF models. Validation AP chooses C; final test data stays sealed.
4. C++ scores the exported models. Every probability must match Python within 1e-9.
5. The report saves PR curves, prevalence, Brier scores, calibration, references, timing and artifact hashes.

`configs/features.json` controls history windows and bounded feature state. `configs/reuse-training.json` controls label horizon, fitting and bootstrap settings. Both are copied into the result directory. The unseen-recency sentinel depends on configured profile length, never future trace length.

Outputs per workload: `features/features.csv`, separate `labels.csv`, two `*-model.json` files, C++ predictions, `prediction-report.json`, and a diagnostic PNG. The top-level `report.md` is the entry point. Labels never enter the C++ feature/scoring interfaces.

This command currently evaluates development validation, not final test performance. The 64-partition pilot has almost universal reuse and is an integration check only. Bootstrap intervals are exploratory; inspect per-phase block counts and the degenerate-resampling flag. A larger agreed profile is still needed.

Feature CPU time includes history updates but excludes CSV I/O and constructor work. Scoring CPU measures batched scaling and sigmoid, excluding parsing/writing. These are not end-to-end cache-policy latency measurements. Feature state capacity is reported; Task 8 must account for the state actually used by each cache policy.

The models are not yet cache admission/eviction policies. That integration is Task 8. Current distance support is squared L2; cosine support remains a separate adapter step.
