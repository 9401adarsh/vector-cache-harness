# LRU implementation

Read `sim/src/cache/lru.cpp` alongside `sim/include/vector_cache_harness/cache/lru.hpp`.

## Behavior

1. A hit moves its partition ID to the most-recent end of the linked order. No byte count changes.
2. An oversized miss bypasses admission and leaves residents intact. Empty partitions also need no resident entry.
3. A fitting miss evicts oldest entries until enough payload capacity is available, then inserts the new entry.
4. Reset clears residents and recency, preserving the configured budget and reserved bookkeeping.

`AccessResult.hit` describes residency before the access. `admitted` means newly inserted on this access, so it is false on hits. `evicted` is a borrowed view of victim IDs, oldest first; consume it before the next access/reset. Each partition ID must have one fixed payload size for the index snapshot.

## Small example

Budget 60 bytes: insert A=24, B=36, hit A, insert C=24. The hit makes A most recent, so C evicts B. A+C occupy 48 bytes. An incoming D=61 bypasses without disturbing A or C.

## Build and check

```sh
cmake -S sim -B build -DH1_ENABLE_LRU_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The fixture covers recency, admission, multiple evictions, oversized bypass, zero capacity, reset and large unsigned byte counts. CTest registration now defaults on; an older build cache may still require the explicit ON option above.

## Replay frozen traces

Prepare the [walkthrough artifacts](running-experiments.md) first. The total allowance includes **cached payload + reserved LRU bookkeeping**.

```sh
build/harness-runtime replay \
  --config configs/lru-total-memory.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --trace data/workloads/glove100-ivf256-public-seed0/random_distinct/manifest.json \
  --output results/my-lru-run
```

Use a new output directory. It receives `metrics.json` and a copy of the config. Metrics record index/trace IDs and the exact config SHA-256. Artifact hashes are verified before replay.

- Cache state resets at each split. `cold` counts the entire split; `warm` excludes its first 100 query events, retaining the cache they built.
- Hits avoid modeled fetches but still count every scanned vector. No vectors are physically scanned during replay.
- Fetch cost is 1 ms per nonempty miss plus bytes / 100 MiB/s. These tunables are modeled storage costs, not measured storage latency.
- `cache_decision_wall_ns` times only calls to LRU, excluding parsing and artifact loading. This diagnostic is not an end-to-end latency benchmark.
- Empty partitions count as accesses, with no hit, miss, fetch or cache entry. Thus hits + misses can be less than accesses.

The example config uses `total_budget_bytes: 26000000`, a fixed diagnostic allowance. For 5% of the GloVe corpus payload, copy the config to a new path and set `total_budget_bytes: 24143685`. LRU subtracts bookkeeping before admitting partitions. Results record `policy_metadata_bytes`, `payload_capacity_bytes`, and peak payload/metadata/total bytes.

## What memory counts?

- One fixed entry per partition stores its payload size and previous/next IDs. Unused entries count too.
- A fixed eviction-ID buffer avoids allocating memory during an access.
- Charge `sizeof(LruCache)` plus both arrays, including C++ padding. Access and reset do not change this allocation.
- This portable convention excludes allocator-private headers/size-class rounding, call stacks, shared index, and simulator/process memory. It is not an RSS limit. Apply the same convention to subsequent policies.

A total budget smaller than bookkeeping cannot instantiate this policy. A budget exactly equal to bookkeeping is the zero-payload control. Full caching needs all partition payload **plus** bookkeeping.

For teaching checks only, `configs/lru-diagnostic.json` retains `payload_budget_bytes`; its output says `metadata_accounted: false` and is not an equal-total-memory comparison. Do not specify both budget fields.

The working trace checks both budget modes, zero/constrained/full payload capacity, split resets, query-based warmup, fetch costs, unchanged scan work, and a case where charging metadata changes residency. C++ also checks repeated evictions and retained metadata after reset.


Verified on macOS arm64: for 64 partitions, bookkeeping is 1,328 bytes (48-byte object + 1,280-byte arrays). The allocation audit intercepts allocation requests and verifies no further allocations during 1,000 accesses plus reset. Recompute on the target compiler/ABI; the runtime reports its own sizes. Linux validation of this change remains pending.
