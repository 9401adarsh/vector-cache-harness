# Baseline capacity checks

Run all three baselines across the four frozen pilot workloads:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m vector_cache_harness.capacity_check \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --workloads data/workloads/sift1m-pilot-seed0 \
  --output results/task5-capacity-matrix
```

Use a new output directory. The command runs 60 serial replays: four workloads × LRU/TinyLFU/GDS × five capacity settings. It stops on a failed check and only writes a completed summary after every run passes.

| Setting | Total budget | Purpose |
|---|---|---|
| 1%, 5%, 20% | Fraction of indexed vector-and-ID payload | Equal total-memory capacity-pressure checks |
| Zero payload | Policy metadata only | Every nonempty access must miss and fetch |
| Full payload | All indexed payload + policy metadata | Only the first access to each partition in each split may miss |

The zero/full settings are correctness controls with policy-specific total budgets, not equal-total-memory comparisons. For this SIFT index, fractional budgets are 5,200,000; 26,000,000; and 104,000,000 bytes.

## What gets checked

- Trace-derived query/access counts and vector-scan work must match in every run.
- Cold counters include the whole split. Warm counters exclude its first 100 queries while retaining their cache state. Train and validation reset independently.
- Zero/full misses and fetched bytes must match an independent CSV oracle. Full-cache misses can remain after warmup if a previously unseen partition appears later.
- Payload + metadata must remain within budget. Fetch cost must equal miss count × request latency + fetched bytes / bandwidth.
- Fractional runs must show capacity pressure; no monotonic improvement across budgets is assumed.

The checker validates accounting for fractional runs; algorithm behavior is separately covered by the policy hand traces and GDS reference simulation. TinyLFU's multiplier10 remains untuned. Final-test queries are excluded.

## Saved outputs

- `summary.json`: completion status, all run records, and warm-validation results.
- `metrics.csv`: 240 rows covering all runs, splits and cold/warm windows.
- `expected-controls.json`: independently calculated zero/full expectations.
- `provenance.json`: exact binary/source/config/build hashes, environment and build flags.
- `runs/` and `configs/`: each run's metrics, resolved config and command log.

Runs are sequential. Timings include measured policy wall time and separate whole-command elapsed time; neither is measured disk latency. The matrix uses the recorded Release build. Do not compare those timings with earlier unoptimized smoke checks as a policy improvement. Memory accounting excludes allocator-private internals and simulator/process RSS, consistently across policies.

Verified 2026-11-26: all 60 runs passed in 176.021 seconds total wall time, with 240 metric rows saved under `results/task5-capacity-matrix`. Active engineering effort was not measured. All three policies showed capacity pressure; this is not a tuned research comparison.
