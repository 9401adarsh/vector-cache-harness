# H2 fixed-snapshot pilot

Run from the harness repository after preparing SIFT, building IVF256, generating the four development workloads, and computing development ground truth.

```sh
cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release -DH1_ENABLE_LRU_TESTS=ON
cmake --build build -j 2
.venv/bin/python -m vector_cache_harness.h2_run \
  --index data/indexes/sift1m-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/sift1m-ivf256-fixed-4000-2000-seed0 \
  --reference data/ground_truth/sift1m-development/manifest.json \
  --output results/task9-h2-fixed
```

On macOS, add `-DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3` when configuring CMake. Use a new output directory for each run. The same command can run on a CPU VM with the artifacts copied over; rebuild there and retain the new calibration/provenance.

## What runs

Prior queries update LRU → freeze the cache before the current query → select partitions → scan/merge actual top-10 → measure recall against exact ground truth.

- Nearest-centroid, relative-distance pruning, and cost-aware selection share each snapshot.
- Default: 32 validation arrivals per workload, 54 selector settings each, 26 MB total cache budget including policy/selector metadata.
- `configs/h2-fixed.json` holds the tunables. Final test queries stay sealed.
- Scan calibration uses eight earlier training queries. It measures the same sequential float64 squared-L2/local-top-10 kernel used for evaluation.

## Read the results

`summary.json` and `metrics.csv` contain averages. `runs/<family>/h2.json` retains each query, snapshot, selected partitions, returned IDs and counters. Per-family logs identify evaluated events; provenance records source/build/binary/config hashes.

Fetched bytes and modeled storage costs are **estimates**, not measured disk I/O. Selector CPU, merge CPU, cache-driver CPU and offline table-building CPU are measured separately. All partitions are scanned once per evaluated query to build private result tables; selected-vector counts still charge every selected partition. Selectors cannot read these tables or ground truth.

Lower bytes at lower recall is a tradeoff, not an improvement. Task 10 compares achieved recall; Task 11 evaluates independently evolving caches.

## Debug one arrival

Copy the config and set `evaluation_positions` to a list of validation positions after warmup. Run one family directly:

```sh
build/harness-h2 --config configs/h2-fixed.json \
  --index data/indexes/sift1m-ivf256-seed0/index/manifest.json \
  --trace data/workloads/sift1m-ivf256-fixed-4000-2000-seed0/random_distinct/manifest.json \
  --reference data/ground_truth/sift1m-development/manifest.json \
  --output results/h2-debug
```

The executable rejects any all-partition top-10 disagreement with the exact reference. Working-slice tests also cover deterministic ties, lambda-zero equivalence, frozen snapshot causality, byte accounting and an adversarial case where a cached substitution loses every true neighbor.
