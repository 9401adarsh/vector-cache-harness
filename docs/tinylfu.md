# TinyLFU admission + LRU eviction

An incoming partition must earn its place when the cache is full.

1. Count the current nonempty access in the frequency sketch, including misses that were rejected or oversized.
2. A hit moves to the most-recent position. Free space admits a fitting miss.
3. Otherwise, find the smallest oldest-first LRU group that frees enough bytes.
4. Admit only if the candidate's estimated frequency exceeds the **sum** for that group. Reject ties without changing residents or recency.

Example: A and B each have frequency 1. C needs both evicted. C's first request has frequency 1: reject. Its second reaches 2: still reject. Its third reaches 3: admit and evict A+B.

## Frequency and aging

Four independent hash rows each hold `sketch_width` byte counters. Counters saturate at 15; the minimum of the four matching counters is the partition's frequency estimate. Collisions can overestimate frequency. Fixed salts and the SplitMix64 finalizer are recorded in `sim/src/cache/tiny_lfu.cpp`.

After `sample_size` nonempty accesses, halve all counters (round down) **before counting the next access**. Saturated accesses still advance this clock. Empty partitions do not. Each split resets residency, counters, and the clock; warmup builds the state used by measured queries.

Resolve the sample size as:

- Mean payload = total indexed payload / partition count, rounded up to whole bytes; empty partitions are included.
- Capacity units = max(1, payload allowance / mean payload, rounded down).
- Sample size = sample multiplier × capacity units. An entirely empty index uses one unit.

The example width is 64. Multiplier 10 is a fixed smoke-check default; the learned-cache comparison runner evaluates 5, 10 and 20 and selects by warm validation fetched bytes. For SIFT's 26,000,000-byte total allowance, this resolves to 30 accesses per sample. Do not describe the default as validation-selected.

## Run

Prepare the [walkthrough artifacts](running-experiments.md) first. This fixed config uses a 26,000,000-byte diagnostic allowance, not exactly 5% of GloVe payload. The walkthrough runner computes the requested fraction from the index and performs tuning.

```sh
build/harness-runtime replay \
  --config configs/tinylfu-total-memory.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --trace data/workloads/glove100-ivf256-public-seed0/random_distinct/manifest.json \
  --output results/my-tinylfu-run
```

The sketch, policy object, LRU arrays and eviction-report buffer all count against the total budget. On the verified macOS ABI, 64 partitions and width 64 reserve **1,624 bytes**, leaving **25,998,376 bytes** for payload. Access, aging and reset allocate no additional heap storage. The shared convention excludes allocator-private internals and process RSS.

## Implementation reference and limits

This is the study's variable-size TinyLFU/LRU variant, not full W-TinyLFU or a Caffeine/Moka reproduction. It has no doorkeeper or admission window. The four-row bounded estimator and periodic halving were checked against [Caffeine's frequency-sketch source](https://raw.githubusercontent.com/ben-manes/caffeine/master/caffeine/src/main/java/com/github/benmanes/caffeine/cache/FrequencySketch.java).

A local reference snapshot is in `docs/references/Caffeine-FrequencySketch.java` (retrieved 2026-11-26; SHA-256 `f198e9cdeff515819238c89968b984e134f4763012ff7e1fc709f9f6df014a67`). Original copyright/license notice retained; it is reference material, not compiled code. Our implementation independently uses byte-stored counters, separate row hashes, fixed request-count aging, and summed variable-size victims. Caffeine uses a packed counter layout and a different aging clock. These implementation differences are intentional and versioned as `cms4_u8_sat15_periodic_halving_v1`.

Hand checks cover ties, learning from rejection, multiple victims, saturation, aging boundaries, reset, bypass, and memory limits. Replay checks preserve vector-scan work and split isolation. Passing them establishes implementation correctness, not an H1 improvement. The fixed-config replay is not tuned; the comparison runner performs validation tuning. Platform-specific allocation sizes should be checked on the target machine.
