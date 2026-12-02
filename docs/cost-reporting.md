# Task 6: counted, measured, and modeled costs

Keep these quantities separate:

| Quantity | Meaning |
|---|---|
| Misses and fetched bytes | Counted from frozen accesses and cache decisions; no physical I/O occurs |
| Scanned vectors / distance evaluations | Trace-derived full-scan work, identical across H1 policies; not executed during replay |
| Policy CPU time | Measured with `CLOCK_THREAD_CPUTIME_ID` around each nonempty policy access |
| Policy wall time | Measured elapsed time around the same access; separate from CPU time |
| Scan CPU coefficient | Measured one-thread resident squared-L2 microkernel |
| Fetch / scan / partial serial cost | Modeled or extrapolated, never observed query latency |

CPU timing includes the two wall-clock reads and instrumentation overhead. Each replay records median CPU/wall costs of 101 empty timing brackets. No subtraction is applied. Policy timing includes dispatch, hit updates, admission, evictions and aging; it excludes parsing, loading, reporting, construction and split reset.

Frozen H1 replay performs no probe selection. `probe_selection_cpu_ns` is **null**, with status `not_executed_frozen_h1_trace`. For H2, the same field will hold thread CPU nanoseconds around actual selection, with status `measured`; that instrumentation belongs to Task 9. Null must never be interpreted as zero measured cost.

## Small example

Two misses fetching 1 MiB total at 1 ms/request and 100 MiB/s cost **12 ms in the storage model**. If 1,000 distances at 1,000 ns each imply 1 ms scanning, and policy CPU measures 2 ms, the partial serial estimate is **15 ms**. A separately measured 3 ms of wall time is not added again.

`estimated_serial_fetch_scan_policy_ms = modeled_fetch_ms + estimated_scan_cpu_ms + measured_policy_cpu_ms`

This is a partial serial component sum. It excludes probe selection, top-k, scheduling and real storage behavior; it does not predict parallel-I/O response time. Shared policy memory remains modeled separately from process RSS.

## Reproduce on this machine or a VM

Build Release, then calibrate locally:

```sh
cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
build/harness-scan-benchmark \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --query-pools data/workloads/sift1m-query-pools/manifest.json \
  --config configs/scan-benchmark.json \
  --output results/my-scan-calibration
```

On macOS, supply the OpenSSL root argument from the main README if discovery requires it.

The benchmark uses the first 65,536 database rows and first 8 **training-pool IDs**, with one warmup and seven measured repetitions. Each repetition computes 524,288 query-vector distances in this profile. Values are loaded and touched before timing, and a checked checksum prevents unused computation. The fixed-thread kernel is sequential float32 squared L2, not native Faiss search. No CPU affinity or clock-frequency lock is applied. Prefix sampling and uniform cost per distance are explicit extrapolation assumptions.

The result records the producing binary hash, CMake configuration hash, compiler, OS, architecture, CPU model, input IDs and config hash. Recalibrate after moving to a different VM or rebuilding the scan binary. The reporter rejects mismatched calibration provenance.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m vector_cache_harness.cost_report \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --workloads data/workloads/sift1m-pilot-seed0 \
  --scan-benchmark results/my-scan-calibration/scan-benchmark.json \
  --output results/my-cost-scenarios
```

This replays four workloads × three policies × hypothetical latencies **0.1/1/10 ms**, holding bandwidth and common budget fixed. GDS actually receives each cost setting; old decisions are not relabeled. TinyLFU remains untuned. Final-test queries remain sealed.

Outputs: `report.md` labels the warm-validation table; `metrics.csv` contains all split/window rows; `summary.json` declares every metric's unit/kind and assumptions. Configs, raw metrics, scan calibration and build/input provenance are retained. Use new output directories; completion is written only after all runs and checks pass.

Verified Task 6 output: `results/task6-cost-scenarios/report.md` (36 runs; 144 metric rows), using `results/task6-scan-benchmark-verified`. In this run, empty timing brackets measured 125 ns CPU, comparable to baseline accesses: raw overhead differences do not establish fine-grained policy speed rankings. See the saved measurement notes. The initial `results/task6-scan-benchmark` calibration is superseded because it predates producer provenance.
