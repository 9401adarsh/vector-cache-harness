# Learned caching

Both learned policies compute causal features and logistic probabilities inside C++ replay and use identical cache rules. History8 stores its own access history. Geometry12 adds only rank/distance history and excludes co-access/spatial state. Legacy15 additionally includes co-access and spatial activity. Training config `extended_feature_count` selects12 or15 (default15); runtime infers the supported prefix from model feature names. Offline feature export remains15columns; only the selected prefix is fitted/scored. Model artifacts and result records identify the feature count.

Example: equal-size/equal-fetch-cost entries with probabilities0.8 and0.2 give the first four times the initial retention priority. After100 queries without access, its priority halves. On a miss, tentatively discard the lowest-priority entries until the candidate fits. If that discards the candidate, keep all original residents. Ties reject the incoming candidate first; resident ties evict older access then smaller ID.

The retention score is probability × fetch cost / payload bytes × exponential age decay. Log comparisons avoid numerical underflow. Hits refresh probabilities; untouched entries are not rescored. Features for the whole current query use prior completed queries only; cache accesses follow probe order. Cache and history reset at split boundaries. Empty/oversized entries bypass admission.

Total memory includes fixed cache arrays, model parameters, feature-engine vectors at allocated capacity, and owning handles. History-only allocates no IVF history arrays. Common index/trace input buffers and allocator-private internals are excluded consistently across policies. Audit output is debugging overhead, not policy storage. Construction and split reset are excluded from measured policy CPU; feature computation, history updates, inference and cache management are included. Storage I/O and vector scans remain modeled, not physically executed.

```sh
.venv/bin/python -m vector_cache_harness.learned_cache_run \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/glove100-ivf256-public-seed0 \
  --models results/glove-public-models \
  --output results/glove-public-cache
```

Use a new output directory. The runner verifies input/model hashes, byte accounting, scan counts and zero/full controls. It compares 1%, 5%, 20% budgets; TinyLFU multiplier 5/10/20 is selected on validation fetched bytes. Learned half-life 100 is fixed. Warmup 200 queries is identical across all policies; cold and warm validation results are saved. Training replay counters are diagnostic only: the model was fitted on that training block.

For debugging, add `audit_decisions: true` to a replay config. The returned `decisions` contain query/partition/split, online probability, hit/admission, eviction IDs and resident payload. Do not enable auditing for overhead measurements. Production config adds `policy: history_prediction` or `ivf_prediction`, `model_path`, `feature_config_path`, and `aging_half_life_queries` to the ordinary replay settings. Paths are explicit; generated run configs use absolute paths and must be regenerated when moving machines.

The development runner binds each model to its workload/trace. Generic replay allows compatible future traces using the same index/features; it never accepts labels or offline predicted-probability files. Decisions can therefore be tested against changed future suffixes.

Validation was used to choose model C and TinyLFU settings. These comparisons are development results, not unbiased final-test performance. Final test data remains sealed. SIFT and GloVe development experiments exist; production Lance integration and H3 are not implemented.


For a complete public-checkout run with twelve inputs, 5% budget and both datasets' metric support, see [running experiments](running-experiments.md). The commands above use the GloVe artifacts produced by that guide. Add `--budget-fractions 0.05 --controls` for the report-sized cache comparison.
