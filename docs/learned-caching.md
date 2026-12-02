# Learned caching

Both learned policies compute causal features and logistic probabilities inside C++ replay and use identical cache rules. History8 stores its own access history. Geometry12 adds only rank/distance history and excludes co-access/spatial state. Legacy15 additionally includes co-access and spatial activity. Training config `extended_feature_count` selects12 or15 (default15); runtime infers the supported prefix from model feature names. Offline feature export remains15columns; only the selected prefix is fitted/scored. Model artifacts and result records identify the feature count.

Example: equal-size/equal-fetch-cost entries with probabilities0.8 and0.2 give the first four times the initial retention priority. After100 queries without access, its priority halves. On a miss, tentatively discard the lowest-priority entries until the candidate fits. If that discards the candidate, keep all original residents. Ties reject the incoming candidate first; resident ties evict older access then smaller ID.

The retention score is probability × fetch cost / payload bytes × exponential age decay. Log comparisons avoid numerical underflow. Hits refresh probabilities; untouched entries are not rescored. Features for the whole current query use prior completed queries only; cache accesses follow probe order. Cache and history reset at split boundaries. Empty/oversized entries bypass admission.

Total memory includes fixed cache arrays, model parameters, feature-engine vectors at allocated capacity, and owning handles. History-only allocates no IVF history arrays. Common index/trace input buffers and allocator-private internals are excluded consistently across policies. Audit output is debugging overhead, not policy storage. Construction and split reset are excluded from measured policy CPU; feature computation, history updates, inference and cache management are included. Storage I/O and vector scans remain modeled, not physically executed.

```sh
.venv/bin/python -m vector_cache_harness.learned_cache_run \
  --index data/indexes/sift1m-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/sift1m-ivf256-fixed-4000-2000-seed0 \
  --models results/task7-ivf256-fixed-4000-2000 \
  --output results/task8-ivf256-validation
```

Use a new output directory. The runner verifies input/model hashes, byte accounting, scan counts and zero/full controls. It compares1%,5%,20% budgets; TinyLFU multiplier5/10/20 is selected on validation fetched bytes. Learned half-life100 is fixed. Warmup200 queries is identical across all policies; cold and warm validation results are saved. Training replay counters are diagnostic only: the model was fitted on that training block.

For debugging, add `audit_decisions: true` to a replay config. The returned `decisions` contain query/partition/split, online probability, hit/admission, eviction IDs and resident payload. Do not enable auditing for overhead measurements. Production config adds `policy: history_prediction` or `ivf_prediction`, `model_path`, `feature_config_path`, and `aging_half_life_queries` to the ordinary replay settings. Paths are explicit; generated run configs use absolute paths and must be regenerated when moving machines.

The development runner binds each model to its workload/trace. Generic replay allows compatible future traces using the same index/features; it never accepts labels or offline predicted-probability files. Decisions can therefore be tested against changed future suffixes.

Validation was used to choose model C and TinyLFU settings. These comparisons are development results, not unbiased final-test performance. Final test data remains sealed; other seeds and GloVe need separate evidence. No extra model family or production Lance integration is implemented here.

## Boosted-tree scorer

Frozen numeric binary histogram-boosted models now export through `python -m vector_cache_harness.export_trees`. The bounded exporter accepts the recorded nearby seed0/1 diagnostic artifacts and verifies input/model hashes, all source probabilities and threshold-boundary routes. No model is fitted during export. JSON stores the baseline logit and numeric tree nodes; leaf values already include learning-rate shrinkage.

Replay accepts `model_family: hist_gradient_boosting` with the existing `history_prediction` or `ivf_prediction` policy. `model_path` points at exported JSON. The rules and feature engine remain unchanged. C++ branches left on `feature <= threshold`, sums one leaf per tree into the baseline and applies a stable sigmoid. Nonfinite inputs and categorical models are unsupported. Parsed JSON is discarded; metadata includes the retained node/root arrays, object and scorer handles.

The runner's optional `--tree-models PATH` adds both tree variants to the existing logistic/baseline matrix; `PATH/nearby_distinct/` contains `history-trees.json` and `history_ivf-trees.json`. Add `--families nearby_distinct --budget-fractions 0.05 --controls` for the bounded comparison. This produces nine candidates (three TinyLFU settings) and seven selected policies, plus zero/full checks. `model_family` separates tree/logistic results in every report row.

Real-input parity evidence is in `results/tree-cache-online-parity/summary.json`. Its audit files are correctness artifacts, not timing benchmarks. Timed runs disable auditing. Final test data remains sealed.

## Report verification, 2026-12-02

Twelve-feature training/export/native scoring/online replay passed independent prefix, cache-decision, reset and total-memory checks. Production build:11CTest and63Python checks passed. Feature-state storage is ordered8<12<15; fixed-size retained buffers are still charged. Current report runners live in the sibling research repository and use only the5%budget. Earlier paragraphs describe historical Task8/boosted diagnostics, not the current minimal report matrix.
