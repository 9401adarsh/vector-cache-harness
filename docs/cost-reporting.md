# Counted, measured, and modeled costs

| Quantity | Meaning |
|---|---|
| Misses and fetched bytes | Counted from accesses and cache decisions; no physical storage I/O |
| H1 scanned vectors | Trace-derived work, identical across cache policies; replay does not execute scans |
| Policy CPU / wall time | Measured around policy operations; not storage-backed query latency |
| H2 scan cost | Estimated from local calibration of the actual metric-specific scan kernel |
| Estimated total cost | Applicable modeled fetch/scan costs plus measured CPU components |

Two misses fetching 1 MiB total at 1 ms/request and 100 MiB/s cost **12 ms in the storage model**. If scan cost is 1 ms and policy CPU is 2 ms, the partial estimate is 15 ms. Do not add wall time again.

`MiB` is 1,048,576 bytes. The 1 ms request overhead and 100 MiB/s transfer rate are configurable assumptions, not measurements of a device. Cache hits still require vector scans.

H1 frozen replay reports probe-selection time as unavailable because no probe selection executes. H2 measures selection and merge CPU separately; evolving runs also account for cache-update overhead. The [workflow](running-experiments.md) produces metrics with these components kept separate.

Timing includes instrumentation overhead and excludes artifact loading, initialization and split reset. Empty timing brackets are recorded, not subtracted. Local contention and CPU architecture affect measured values. Rebuild and recalibrate after moving to another machine; retain the environment, input identities and source/binary/config hashes.

The optional `harness-scan-benchmark` and `vector_cache_harness.cost_report` utilities implement a separate squared-L2-only baseline cost diagnostic. They require a SIFT index, query-pool artifacts and a matching calibration file; they are not the GloVe H2 calibration path. They replay LRU and TinyLFU independently under hypothetical storage latencies. Their capacity/timing controls do not establish a research improvement.

Memory budgets cover charged policy allocations and resident payload, not allocator-private internals or process RSS. Common input buffers are excluded consistently. Estimated costs do not model parallel I/O, a production scheduler or real storage behavior.
