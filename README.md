# Vector cache harness

CPU experiments for IVF partition caching and probe selection on **SIFT1M** and **GloVe-100**. Python prepares data, builds indexes and fits models; C++ replays cache decisions and executes the H2 search kernels.

## What it tests

| Experiment | Fixed | Varied | Main measurements |
|---|---|---|---|
| H1: partition caching | Ordered partition accesses and total byte budget | LRU, TinyLFU/LRU, history predictor, history + IVF predictor | Reuse AP, fetched bytes, cache hits, policy overhead |
| H2: probe selection | Query arrivals and LRU policy | Nearest-centroid, geometric, cost-aware probing | Recall@10, fetched bytes, estimated cost |

The report's learned comparison uses **8 history inputs versus 12 inputs**. The four added inputs are current probe rank, current relative centroid distance, and the mean of each over the partition's previous four accesses. Both predictors use logistic regression. See [prediction](docs/reuse-prediction.md) and [retention rules](docs/learned-caching.md).

A cache hit avoids a modeled fetch, not the vector comparisons. H1 replays frozen accesses; H2 searches selected vectors and measures recall against exact answers. No physical storage fetches or production Lance integration are implemented. H3 joint optimization remains unimplemented.

## Install and check

```sh
git clone https://github.com/9401adarsh/vector-cache-harness.git
cd vector-cache-harness
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release -DH1_ENABLE_LRU_TESTS=ON
cmake --build build -j 2
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest -q -p no:cacheprovider
```

Requirements: Python, a C++20 compiler, CMake >= 3.20, and OpenSSL development headers. On Apple Silicon macOS, if OpenSSL is not discovered, add `-DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3` to the CMake configure command. Run commands from the repository root.

The recorded report environment was Python 3.14.3, macOS arm64, AppleClang 21, CMake 4.3.0 and OpenSSL 3.6.1. Python pins are recorded in `requirements-lock.txt`; availability on another platform is not guaranteed. An earlier Linux ARM64 Docker run verified a small correctness slice, not the current full dataset matrix. Rebuild and run the checks on your VM before experiments. No GPU is required.

## Run experiments

1. [Download and prepare the datasets](data/README.md).
2. [Build an index, generate workloads, fit H1 models, and run H1/H2](docs/running-experiments.md).
3. Read generated `report.md`, `metrics.csv` and `summary.json`; retain configs and input/source hashes with results.

Every output directory must be new. Raw data, prepared arrays, indexes, models and results are generated locally and ignored by Git. Keep artifact directory relationships intact when moving them to a VM; regenerate configs containing absolute paths and recalibrate scan costs there.

## Report profile and reproducibility boundary

The December 2026 report used IVF256, seed 0, 4,000 training and 2,000 validation events per workload, eight H1 probes/query, a 100-query reuse horizon, a 5% total policy-memory budget and 200 warmup queries. Workloads were random distinct, stationary hotspots, shifting hotspots and nearby distinct. Only hotspot streams allowed repeats. Final test remained unused.

The report used commit [`ca2218d`](https://github.com/9401adarsh/vector-cache-harness/tree/ca2218daac2483587dfa9284aa127aa72c5c67a7). This checkout provides a standalone runnable workflow. Exact report orchestration, frozen settings and tables remain in a separate, unpublished research repository. Report SIFT streams were generated on IVF64 and retraced against IVF256; generating them directly on IVF256 changes the workload.

## Read the measurements correctly

- **AP:** future-reuse prediction quality, not retrieval recall. Check positive-label prevalence too.
- **Recall@10:** fraction of exact top-10 neighbors returned by H2.
- **Fetched bytes:** simulated cache-miss payload. `MiB` means 1,048,576 bytes.
- **Estimated cost:** modeled fetch + scan cost and applicable measured CPU components. Default fetch assumptions are 1 ms/request and 100 MiB/s; neither is measured disk latency.
- **Policy memory:** charged allocated policy state plus resident payload, not process RSS. Common input buffers and allocator-private overhead are excluded consistently.

Validation selects model regularization and TinyLFU tuning. These are development comparisons, not unbiased final-test results. Lower bytes at lower recall is a trade-off, not automatically an improvement.

## Repository map

| Path | Contents |
|---|---|
| `vector_cache_harness/` | Data adapters, index/artifact handling, workloads, training and experiment runners |
| `sim/` | C++ replay, predictors, probe selection and search kernels |
| `configs/` | Example feature, policy and experiment settings |
| `tests/`, `sim/tests/` | Scientific correctness, interoperability and memory-accounting checks |
| `data/README.md`, `docs/` | Acquisition, runnable workflow and policy details |

Policy details: [LRU](docs/lru-start.md), [TinyLFU/LRU](docs/tinylfu.md), [learned retention](docs/learned-caching.md). Measurement details: [capacity checks](docs/capacity-checks.md), [cost reporting](docs/cost-reporting.md), [H2 execution](docs/h2-fixed-snapshots.md).
