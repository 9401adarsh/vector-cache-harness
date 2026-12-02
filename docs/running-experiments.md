# Run H1 and H2 from a public checkout

This walkthrough uses the exact GloVe-100 angular benchmark and only files in this repository. It creates a **new development run**, not the separate report's frozen analysis bundle. Build and test first using the [README](../README.md); then download/prepare GloVe using the [data guide](../data/README.md). Run every command from the repository root.

## 1. Build the index and exact validation answers

```sh
.venv/bin/python -m vector_cache_harness.build \
  --prepared data/prepared/glove100-angular/manifest.json \
  --output data/indexes/glove100-ivf256-seed0 \
  --partitions 256 --seed 0 --learning-source database --learning-rows 100000

.venv/bin/python -m vector_cache_harness.reference \
  --prepared data/prepared/glove100-angular/manifest.json \
  --pools-output data/workloads/glove100-query-pools \
  --reference-output data/ground_truth/glove100-validation \
  --split-counts 6000 2000 2000 --reference-splits validation
```

The first command learns centroids from corpus vectors, then assigns the corpus to fixed partitions. Queries do not train the index. The second creates disjoint query pools and exact answers for validation only. The HDF5 `train` array is the corpus and `test` array is the source query pool; those names are not our research splits.

## 2. Create run configs and generate four workloads

The following writes three configs under ignored `results/`. Existing files are not overwritten.

```sh
.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path
out = Path('results/local-configs')
out.mkdir(parents=True, exist_ok=False)
workload = {
    'configuration_id': 'public-glove-ivf256-seed0',
    'search': {'nprobes': 8, 'k': 10},
    'profiles': {'pilot': {
        'index': {'partitions': 256}, 'workload_seeds': [0],
        'split_events': [4000, 2000, 2000], 'hot_regions': 64,
        'hot_event_fraction': 0.8, 'shift_period_query_events': 200,
        'nearby_neighbor_candidates': 10, 'hotspot_allow_repeats': True}}}
training = json.loads(Path('configs/reuse-training.json').read_text())
training['extended_feature_count'] = 12
h2 = json.loads(Path('configs/h2-fixed.json').read_text())
h2.update(total_budget_bytes=24143685, evaluation_queries=256)
for name, value in [('workloads', workload), ('training12', training), ('h2-fixed', h2)]:
    (out / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n')
PYTHON

.venv/bin/python -m vector_cache_harness.workloads \
  --config results/local-configs/workloads.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --pools data/workloads/glove100-query-pools/manifest.json \
  --output data/workloads/glove100-ivf256-public-seed0
```

Each family has 4,000 training and 2,000 validation events. The generator writes only those two splits, despite reserving a final-test count in the profile. Random and nearby queries are distinct; hotspot streams permit repeats. Each event produces eight ordered partition accesses. These traces contain no future-reuse labels or cache decisions.

## 3. H1: fit models, then replay cache policies

```sh
.venv/bin/python -m vector_cache_harness.train_reuse \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/glove100-ivf256-public-seed0 \
  --feature-config configs/features-8000.json \
  --config results/local-configs/training12.json \
  --output results/glove-public-models

.venv/bin/python -m vector_cache_harness.learned_cache_run \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/glove100-ivf256-public-seed0 \
  --models results/glove-public-models \
  --feature-config configs/features-8000.json \
  --budget-fractions 0.05 --controls \
  --output results/glove-public-cache
```

Training compares history8 with geometry12, selects each model's C using validation AP, and checks Python/C++ probability agreement. Labels use the next 100 query events and never enter online decisions. Prediction evaluation excludes split tails without a complete future window.

Replay compares LRU, TinyLFU/LRU and the two learned policies at the same total budget. TinyLFU multiplier 5/10/20 is selected using warm validation fetched bytes. The learned score uses probability × fetch cost / bytes, with a 100-query aging half-life. `--controls` additionally checks zero/full payload capacity. Histories and caches reset between splits; first 200 validation events warm the cache.

Read `results/glove-public-models/report.md` for prediction and `results/glove-public-cache/report.md` for caching. `metrics.csv` and `summary.json` contain machine-readable details. AP changes and byte savings measure different outcomes.

## 4. H2: compare identical pre-query caches

```sh
.venv/bin/python -m vector_cache_harness.h2_run \
  --config results/local-configs/h2-fixed.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --workloads data/workloads/glove100-ivf256-public-seed0 \
  --reference data/ground_truth/glove100-validation/manifest.json \
  --output results/glove-public-h2-fixed
```

This uses a common LRU-driven pre-query cache snapshot for each strategy. It evaluates 54 configurations on 256 validation arrivals per workload. Selector choices do not update the cache shown to subsequent queries. Read `metrics.csv`, `summary.json`, and per-family `runs/<family>/h2.json`.

## 5. H2: run an independent LRU stream

This example compares three explicit settings. It is not the report's target-selection procedure. Freeze settings before examining their stream results.

```sh
.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path
cfg = json.loads(Path('results/local-configs/h2-fixed.json').read_text())
cfg.update(mode='evolving', cache_policies=['lru'], all_partition_checks=16,
    selectors=[
        {'strategy': 'nearest', 'probes': 32, 'alpha': 1.0, 'lambda': 0.0},
        {'strategy': 'geometric', 'probes': 32, 'alpha': 2.0, 'lambda': 0.0},
        {'strategy': 'cost_aware', 'probes': 32, 'alpha': 1.0, 'lambda': 0.1}])
with Path('results/local-configs/h2-evolving.json').open('x') as f:
    json.dump(cfg, f, indent=2)
PYTHON

build/harness-h2 \
  --config results/local-configs/h2-evolving.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --trace data/workloads/glove100-ivf256-public-seed0/random_distinct/manifest.json \
  --reference data/ground_truth/glove100-validation/manifest.json \
  --output results/glove-public-h2-random-stream
```

Each selector maintains its own LRU cache through the validation stream. `evolving.json` contains its per-query results and cold/warm aggregates. Change the trace family and output path to run the other workloads. The research repository's additional audit, frozen-target selection and report-plot scripts are not bundled here.

Compare achieved Recall@10 with bytes and estimated cost. Do not call lower cost a gain without reporting its recall loss. Measured CPU components vary by machine; modeled storage cost is not measured disk latency.
