# Vector cache harness

Current harness: IVF_FLAT on SIFT squared L2 and GloVe-100 cosine, shared artifacts, deterministic scans, and C++ cache replay/search. LRU, TinyLFU/LRU, GDS and learned history/history-plus-IVF policies include memory accounting. SIFT development comparisons exist; GloVe Task 12 validation is complete; see [results and limitations](../research/reports/glove-validation.md). Held-out final comparisons and the full research matrix remain outstanding.

## December report comparison

The current report compares history8 against history+geometry12 (current/previous mean probe rank and relative centroid distance). Set `extended_feature_count: 12` in the training JSON; the default15-feature mode remains available for historical reproduction. The online12-feature engine omits co-access/spatial allocations and computation, while charging its actual retained model/output buffers.

[Reproduce the report](../research/reports/report-rerun-2026-12-02/README.md) covers both datasets, fresh training/cache replay, fixed-LRU H2, compact tables/figures, and raw-input regeneration. [Current numbers](../research/reports/report-rerun-2026-12-02/RESULTS.md) must not be confused with earlier15-feature results. The final test set remains unused.

## Reproduce locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
cmake -S sim -B build -DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3
cmake --build build -j 2
.venv/bin/python -m pytest -q -p no:cacheprovider
```

On Linux, install a C++20 compiler, CMake and OpenSSL development package; omit the macOS `OPENSSL_ROOT_DIR` argument when OpenSSL is discoverable. Linux ARM64 container build/testing passed on 2026-11-25; x86 Linux and full datasets remain unverified. Python package pins were verified with Python 3.14.3 on macOS arm64; this is not yet a cross-platform wheel lock.

Observed CMake build: AppleClang 21.0.0.21000101 (`/usr/bin/c++`), CMake 4.3.0, OpenSSL 3.6.1. An earlier environment inventory found Homebrew Clang 22; that is not the compiler this build selected.

## Current modules

- `vector_cache_harness/index.py`: native Faiss build/assignment, partition access, deterministic NumPy reference scan. Not a performance benchmark.
- `vector_cache_harness/artifacts.py`: little-endian float32/uint64 files, SHA-256 manifests, saved Faiss index.
- `sim/src/main.cpp`, `artifact_io.cpp`, `replay.cpp`: CLI, hashed artifact loading, tiny-index inspection, and LRU replay with explicit total/payload budget modes.
- `tests/` and `sim/tests/`: working-slice checks cover geometry, data/artifact preservation, query pools, workloads, replay accounting, learned policies and actual H2 scanning, including cosine. Correctness checks do not establish a research improvement.

The export bundle contains `prepared/` (database and original IDs) and `index/` (centroids, offsets, member row positions, native Faiss index). Query pools and frozen workload traces are exported separately. Member values are database row positions, not original IDs. For partition p, members[offsets[p]:offsets[p+1]] supplies its rows.

`build/harness-runtime inspect-index --index PATH/index/manifest.json` emits the decoded tiny fixture as JSON. It intentionally dumps arrays for the round-trip check; do not use it to dump full research datasets. Use the separate `replay` command for frozen traces; see [LRU instructions](docs/lru-start.md).

Data, build outputs, virtual environments and results are ignored by Git. The source is versioned locally; no remote publication is part of the report run.

## Verified Linux container slice

```sh
docker build -t vector-cache-harness:linux-check .
docker run --rm vector-cache-harness:linux-check
```

On 2026-11-25 the Linux ARM64 image built successfully and reported **4 passed in 0.14s**. This verifies the synthetic IVF and Python/disk/C++ slice only. It does not establish benchmark performance or x86 compatibility. Docker Desktop was used locally; no cloud VM was provisioned.

Base image is pinned by digest in Dockerfile. Tested resulting image ID: `sha256:d2990eef131f8d22ed0d0adddd27497a266d6ea3c81143377d0d545fe3d03c94`. Apt packages are not snapshot-pinned, so a later rebuild can select newer OS packages; preserve the tested image or record package versions when reproducing results. Initial build failed because make was absent from the slim image; Dockerfile now installs it explicitly.

SIFT and GloVe fetch/conversion instructions: [data/README.md](data/README.md). The earlier Linux run covered only the original four-check slice; current LRU/replay Linux verification is pending.

## LRU cache component

The C++ LRU component is implemented; see [docs/lru-start.md](docs/lru-start.md). It now replays frozen traces and reports cold/warm counters. Total-memory mode charges reserved policy bookkeeping; the earlier payload-only diagnostic remains explicitly labeled. Enable `H1_ENABLE_LRU_TESTS=ON` in existing CMake builds. The Docker test command now runs CTest and the Python suite.

TinyLFU admission rules, configuration and estimator reference: [docs/tinylfu.md](docs/tinylfu.md). The current sample multiplier is an untuned implementation default.

GDS priorities, aging and source reference: [docs/gds.md](docs/gds.md). Task 5 capacity controls passed: 60 SIFT runs across all three policies and four workloads.

The 60-run baseline capacity/control command is documented in [docs/capacity-checks.md](docs/capacity-checks.md). It writes a completion report only after every accounting check passes.

Latest verified capacity report: `results/task5-capacity-matrix/summary.json` (60 runs, 240 metric rows). These are correctness controls; TinyLFU remains untuned and these controls predate learned predictors.

Task 6 measured/modelled cost components and VM recalibration: [docs/cost-reporting.md](docs/cost-reporting.md). Frozen H1 replay reports probe-selection timing as unavailable.

Task 6 completed for H1: `results/task6-cost-scenarios/report.md` contains 36 verified storage-scenario runs with separately labeled measurements/models. Task 7 prediction plumbing is described in [docs/reuse-prediction.md](docs/reuse-prediction.md); online learned cache policies are implemented; see [docs/learned-caching.md](docs/learned-caching.md) for rules and validation commands.

H2 actual-search fixed-snapshot pilot: [docs/h2-fixed-snapshots.md](docs/h2-fixed-snapshots.md). Nearest, geometric and cost-aware selectors report actual Recall@10. Fixed-snapshot and evolving-cache SIFT validation comparisons exist; final-test evaluation is still outstanding. Keep fetched bytes, modeled storage/search cost and measured CPU time distinct.
