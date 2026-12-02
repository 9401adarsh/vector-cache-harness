# H2: fixed snapshots and query streams

Use the [standalone workflow](running-experiments.md) for complete commands and configs with GloVe artifacts. Both squared L2 and cosine are supported.

## Identical pre-query cache contents

An LRU driver processes the baseline trace. Before each evaluated query, all selectors receive the same cache snapshot. Their probe choices do not update the driver's cache for later queries.

`python -m vector_cache_harness.h2_run` evaluates all four workload families and audits the results. The built-in example config evaluates 32 validation queries with a 26,000,000-byte allowance. The walkthrough explicitly changes these to 256 queries and 24,143,685 bytes for GloVe. Its grid has 54 settings.

Outputs are `metrics.csv`, `summary.json`, `provenance.json`, and `runs/<family>/h2.json`. Each row reports achieved recall, bytes and separate cost/time components. Input hashes and exact top-10 agreement are checked.

## Independent cache per selector

`build/harness-h2` also accepts `mode: evolving`, an explicit `selectors` list, and `cache_policies: ["lru"]`. Each strategy processes the query stream and updates its own cache. Different selected partitions can therefore change later residency and cost. The walkthrough runs one family; repeat with a new trace and output directory for each family.

`evolving.json` contains per-query results and cold/warm summaries. Settings should be frozen before examining their stream results. Evolving caches alone do not implement H3 joint optimization.

## Interpretation and debugging

Selectors use centroid distances and permitted cache metadata, never exact answers or future accesses. Actual selected-vector results are compared with exact ground truth. Fixed-snapshot execution builds private per-partition result tables for evaluation; selectors cannot read them. Every selected partition's scan work remains charged.

Working-slice checks cover deterministic ties, lambda-zero equivalence to nearest probing, cache causality, byte accounting and a cached substitution that loses all true neighbors. Use an explicit short `evaluation_positions` list in a fixed config to inspect a few arrivals; retain the input/config identities and raw JSON when debugging.

Compare Recall@10 against bytes or estimated cost. Lower bytes at lower recall is a trade-off, not automatically an improvement. The runtime does not perform physical storage fetches, so estimated cost must not be labeled measured disk latency.
