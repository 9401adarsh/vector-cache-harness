# GreedyDual-Size (GDS)

**Higher retention priority means keep longer. Evict the lowest priority first.**

On insertion or a hit, store `H = L + fetch_cost / payload_bytes`. `L` starts at zero. When space is needed, evict the lowest-H resident and set L to that evicted score. Repeat until the incoming partition fits, then calculate its priority using the final L. Other residents retain their stored scores.

Example: A has priority 8 and B has priority 3. Evict B first and set L=3. A stays at 8. A later hit refreshes A using the current L and A's fetch cost per byte.

Fetch cost uses the same model as replay counters: request latency plus transfer time. Defaults are 1 ms and 100 MiB/s. These are modeled costs, not measured disk latency. Hits avoid this fetch but still count all vector scans.

## Rules and storage

- Equal priorities evict the lowest partition ID first; priorities are float64.
- Empty and oversized partitions bypass admission without evictions or changes to L.
- Each split resets residency and L; warmup populates the state used by subsequent queries.
- An indexed min-heap updates priorities without stale entries. Hits and individual evictions take O(log partition count).
- The policy object, dense entries, heap-ID array and eviction-report buffer all count against the total budget, including padding and unused slots. Access and reset allocate nothing.

On the verified macOS ABI, 64 partitions use **2,120 metadata bytes**, leaving **25,997,880 payload bytes** from the 26,000,000 total budget. As with other policies, allocator-private internals and process RSS are outside the declared C++-storage convention.

## Run

```sh
build/harness-runtime replay \
  --config configs/gds-total-memory.json \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --trace data/workloads/sift1m-pilot-seed0/random_distinct/manifest.json \
  --output results/my-gds-run
```

Results record `priority_version: gds_cost_per_byte_v1` and the partition-ID tie rule. Existing output directories are preserved; choose a new one.

## Source and verification

Algorithm order was checked against Section 4 / Figure 5 of Cao and Irani's [Cost-Aware WWW Proxy Caching Algorithms](https://www.usenix.org/legacy/publications/library/proceedings/usits97/full_papers/cao/cao.pdf). The [local paper](../../research/papers/cao-irani-greedydual-size.pdf) has SHA-256 `161dabad58781e336617ac2304614718598bdeac9d7ee682e3d1088c7b4a2142` (downloaded 2026-11-26). Oversized bypass and deterministic ID ties are this harness's explicit rules.

Checks cover hit refresh, final aging offset after multiple evictions, priority ties, reset/bypass, metadata budgeting, and 600 accesses against an independent scan-based reference. Replay checks confirm identical counters across repeated runs (timings excluded), split isolation, and unchanged scan work. The 60-run SIFT capacity-control matrix passed. Linux revalidation remains pending; correctness does not establish an H1 improvement.
