# Dataset acquisition and preparation

## SIFT1M

Run commands from the harness repository root. The Python environment must contain NumPy; the fallback reader also requires h5py.

## 1. Download from the primary provider

```sh
mkdir -p data/raw
curl -fL --connect-timeout 20 --retry 2 \
  ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz \
  -o data/raw/sift.tar.gz.part
```

Only after curl exits successfully, rename the file:

```sh
mv data/raw/sift.tar.gz.part data/raw/sift.tar.gz
```

Do not overwrite an existing verified archive. The `.part` suffix keeps an incomplete download distinguishable from a usable archive.

## 2. Verify and extract

```sh
shasum -a 256 data/raw/sift.tar.gz
tar -tzf data/raw/sift.tar.gz
tar -xzf data/raw/sift.tar.gz -C data/raw
```

The archive downloaded from the primary provider on 2026-11-25 was **168,280,445 bytes**, with SHA-256:

```text
92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a
```

This is our recorded download checksum, not a separately verified provider-published checksum. Investigate a mismatch before using a different archive. Check the archive listing before extraction: expected entries are the `sift/` directory and the four files below.

| Extracted file under `data/raw/sift/` | Expected shape | Purpose |
|---|---|---|
| `sift_base.fvecs` | 1,000,000 × 128 | Searchable database |
| `sift_query.fvecs` | 10,000 × 128 | Query pool |
| `sift_learn.fvecs` | 100,000 × 128 | Optional centroid-learning input |
| `sift_groundtruth.ivecs` | 10,000 × 100 | Provider neighbor IDs |

An fvecs row contains a little-endian int32 dimension followed by that many float32 values. Ivecs uses int32 values after the dimension. Neither file type is a plain float matrix.

## 3. Check the files

```sh
.venv/bin/python - <<'PYTHON'
from pathlib import Path
import numpy as np
root = Path('data/raw/sift')
expected = {'sift_base.fvecs': (1000000, 128),
            'sift_query.fvecs': (10000, 128),
            'sift_learn.fvecs': (100000, 128),
            'sift_groundtruth.ivecs': (10000, 100)}
for name, (rows, dim) in expected.items():
    path = root / name
    assert path.stat().st_size == rows * (dim + 1) * 4, name
    words = np.memmap(path, dtype='<i4', mode='r', shape=(rows, dim + 1))
    assert np.all(words[:, 0] == dim), name
    for start in range(0, rows, 10000):
        block = words[start:start + 10000, 1:]
        if name.endswith('.fvecs'):
            assert np.isfinite(block.view('<f4')).all(), name
        else:
            assert ((block >= 0) & (block < 1000000)).all(), name
    print(name, rows, dim, 'OK')
PYTHON
```

Use squared L2 without normalization or a square root. Preserve source row numbers as original IDs. These checks validate structure and values; provider neighbor correctness and tie ordering still need verification before using its ground truth.

## Explicit fallback: only if primary acquisition fails

```sh
curl -fL --connect-timeout 20 --retry 2 \
  https://ann-benchmarks.com/sift-128-euclidean.hdf5 \
  -o data/raw/sift-128-euclidean.hdf5.part
```

After success, rename the `.part` file and record its SHA-256. The HDF5 file uses `train` for database vectors and `test` for queries; inspect `neighbors`/`distances` before reuse. It is an alternative input format, not an archive containing the four TexMex files. Do not assume a separate learning pool exists; the configured database-learning path can be used and must be recorded. Do not compare Euclidean distance values directly with squared-L2 scores.

## Acquisition record and disk use

Record the actual source URL, fallback reason if any, acquisition timestamp, archive/file byte counts, SHA-256 values, shapes, preprocessing and checks in `data/raw/sift-acquisition.json`. The first acquisition record already exists locally: **primary provider succeeded; no fallback used**.

The compressed archive is about 160 MiB; extracted files use about 550 MiB. Prepared arrays and index artifacts require additional space. Raw/generated files stay out of Git; this README is versionable.

## Convert to the shared prepared format

With the primary SIFT files and `data/raw/sift-acquisition.json` present:

```sh
.venv/bin/python -m vector_cache_harness.data \
  --source data/raw/sift \
  --output data/prepared/sift1m-texmex
```

The destination must not already exist. This writes database/query/learning float32 files, matching original uint64 ID files, and a manifest with shapes, source/output hashes and squared-L2 conventions. Values are not normalized. Conversion uses chunks rather than copying the full corpus into a second RAM array.

Verified 2026-11-25: all 1,000,000 database, 10,000 query and 100,000 learning vectors match their source values exactly; all original IDs match source row numbers. Six output files total 577,200,000 bytes (about 551 MiB); output hashes and lengths verified. No index or cache results are produced by preparation.

The SIFT command implements the primary fvecs path. The SIFT HDF5 fallback adapter is not implemented; the GloVe HDF5 path is described below.

## Build the development IVF index

```sh
.venv/bin/python -m vector_cache_harness.build \
  --prepared data/prepared/sift1m-texmex/manifest.json \
  --output data/indexes/sift1m-ivf64-seed0 \
  --partitions 64 --seed 0 --learning-source learn
```

Uses all 100,000 learning vectors, 20 clustering iterations and one Faiss thread, then assigns the full million-vector database. Queries are not loaded for building. Use `--learning-source database` to learn from database vectors instead. Training subsampling is disabled for the chosen source; settings and a learning-value hash are recorded. Existing output directories are not overwritten.

Observed 2026-11-25: 64 nonempty partitions, ranging from 5,181 to 34,814 vectors; 520,000,000 modeled payload bytes. Every database row belongs exactly once. Reloading the native Faiss file reproduced all exported centroids and membership lists. Files occupy 528,066,707 bytes; prepared data is referenced rather than re-exported. Build-report elapsed time was approximately 1.67 seconds for this invocation, not a search benchmark. Real-query exact-search validation remains pending.

## Verify real-query search

```sh
.venv/bin/python -m vector_cache_harness.verify \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --output results/sift1m-correctness/query-checks.json \
  --queries 10
```

Verified 2026-11-25: queries 0–9 passed all-partition top-10 comparison against an independent chunked float64 exhaustive scan of the million-vector corpus. The native nearest-eight centroid order and top-10 within those selected lists also matched independent calculations. Ties are resolved by original vector ID; a range search includes all candidates at the kth distance before tie sorting. Report records exact IDs/squared distances, probe IDs and artifact identities.

This is a correctness sample, not full ground truth, measured cache benefit or a final-test evaluation. Only the initial development query rows are used. Use a fresh report path for another check; existing reports are not overwritten.

## Query pools and development exact answers

```sh
.venv/bin/python -m vector_cache_harness.reference \
  --prepared data/prepared/sift1m-texmex/manifest.json \
  --pools-output data/workloads/sift1m-query-pools \
  --reference-output data/ground_truth/sift1m-development \
  --split-counts 6000 2000 2000
```

Pools preserve prepared query order: original IDs 0–5999 train, 6000–7999 validation, 8000–9999 test. These are candidate pools, not the pilot event counts; workloads will draw 1,200/400/400 events respectively. The test pool remains sealed.

Exact answers are computed only for the 8,000 training/validation queries using exhaustive Faiss flat squared-L2 search. At the top-10 boundary, tied candidates are gathered before sorting by original ID. The offline computation uses batches of 64 and one Faiss thread; this is reference preparation, not the serial query experiment. It does not reuse provider neighbor answers. Reference artifacts include query IDs, neighbor IDs, squared distances and parent identities. Existing output directories are not overwritten.

## Generate pilot workloads and frozen traces

```sh
.venv/bin/python -m vector_cache_harness.workloads \
  --config ../research/experiments/configs/h1-draft.json \
  --index data/indexes/sift1m-ivf64-seed0/index/manifest.json \
  --pools data/workloads/sift1m-query-pools/manifest.json \
  --output data/workloads/sift1m-pilot-seed0
```

Each family directory contains `events.csv`, `accesses.csv`, `manifest.json`, and `summary.json`. There are 1,200 training events, 400 validation events, and 8 accesses per event. Final-test events are not generated. Each stream has distinct query IDs; different families may use the same query IDs. Trace rows contain no labels, ground truth or cache outcomes.

The same seed defines four disjoint 16-region hotspot sets; stationary uses the first set. Shifting cycles sets every 200 events, continuing phase numbering across the training/validation boundary; policy history will still reset at that boundary. Hot/cold selections are sampled uniformly among eligible unused query IDs, with exactly 80% hot events per phase. Nearby steps select uniformly among the 10 nearest unused queries with query-ID distance ties. Unsupported/insufficient coverage fails rather than introducing repeats.

Verified 2026-11-25: all four stream manifests regenerate identically; no repeated IDs or final-test query use; all 51,200 combined trace rows match centroid rankings, distances, membership counts and payload sizes. Local suite: 11 passed. Consecutive probe-set overlap (shared partitions divided by eight) is approximately 15% for random traffic and 73% training / 80% validation for nearby traffic. Hotspot streams are only around 15–17% under this preset: the intended query-region skew does not guarantee a large probe-overlap effect or cache benefit.


## GloVe-100: acquire the declared benchmark

Run from the harness root. Use this exact corpus; do not substitute another GloVe release.

```sh
mkdir -p data/raw/glove100
curl -fL --connect-timeout 20 --retry 2 \
  https://ann-benchmarks.com/glove-100-angular.hdf5 \
  -o data/raw/glove100/glove-100-angular.hdf5.part
```

After successful download, rename the `.part` file and check its hash:

```sh
mv data/raw/glove100/glove-100-angular.hdf5.part data/raw/glove100/glove-100-angular.hdf5
shasum -a 256 data/raw/glove100/glove-100-angular.hdf5
```

Recorded download: **485,413,888 bytes**, SHA-256:

```text
544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4
```

This is our observed checksum, not an independently published provider checksum. Investigate mismatches. Local provenance is recorded in `data/raw/glove100/glove-acquisition.json`; preparation also records the source URL, hash, size and shapes.

| HDF5 array | Role in our harness | Shape |
|---|---|---|
| `train` | Searchable corpus | 1,183,514 × 100 |
| `test` | Candidate query pool | 10,000 × 100 |

Those source names do not define our research splits. The source `distance` attribute must be `angular`. Provider neighbor/distance arrays are not reused as ground truth.

## GloVe preparation and index

```sh
.venv/bin/python -m vector_cache_harness.data \
  --dataset glove100 \
  --source data/raw/glove100/glove-100-angular.hdf5 \
  --output data/prepared/glove100-angular

.venv/bin/python -m vector_cache_harness.build \
  --prepared data/prepared/glove100-angular/manifest.json \
  --output data/indexes/glove100-ivf256-seed0 \
  --partitions 256 --seed 0 --learning-source database --learning-rows 100000
```

Preparation rejects nonfinite values, divides each nonzero vector by its float64 norm, and stores float32. Zero vectors are excluded; `exclusions.json` lists their original source row IDs. Retained vectors keep their original IDs.

The shared format is unchanged: little-endian float32 vector arrays, uint64 original-ID arrays, and a manifest with shapes, hashes and metric conventions. GloVe has no separate learning array; the builder samples 100,000 corpus rows deterministically. It records the learning IDs/hash, builds 256 spherical centroids with 20 iterations and one Faiss thread, then assigns every corpus row once.

Cosine distance is `clamp(1 - dot, 0, 2)`, with sequential float64 accumulation over stored float32 values. Centroids are normalized too. Zero/empty centroids are excluded from probing and recorded. Equal centroid distances use partition ID; equal vector distances use original row ID.

Observed preparation/build: all **1,183,514 corpus vectors and 10,000 queries retained**, with no zero-vector exclusions; **256 nonempty partitions**, ranging from 1,440 to 9,493 vectors. Modeled corpus payload is 482,873,712 bytes. These are input/build checks, not evidence of cache improvement.

## GloVe query pools, reference and workloads

```sh
.venv/bin/python -m vector_cache_harness.reference \
  --prepared data/prepared/glove100-angular/manifest.json \
  --pools-output data/workloads/glove100-query-pools \
  --reference-output data/ground_truth/glove100-validation \
  --split-counts 6000 2000 2000 --reference-splits validation

.venv/bin/python -m vector_cache_harness.workloads \
  --config ../research/experiments/configs/glove-task12-workloads.json \
  --index data/indexes/glove100-ivf256-seed0/index/manifest.json \
  --pools data/workloads/glove100-query-pools/manifest.json \
  --output data/workloads/glove100-ivf256-4000-2000-seed0
```

The pools contain original query IDs 0–5999 / 6000–7999 / 8000–9999. Exact top-10 answers are computed for **validation only**; final-test answers and events remain ungenerated. Reference scoring checks every corpus row with float64 BLAS, retains all boundary candidates under a conservative rounding bound, and reranks them with the declared sequential score and original-ID ties. This assumes ordinary IEEE binary64 BLAS; the bound and method are recorded in the manifest.

Each of the four families has 4,000 training and 2,000 validation events, with eight frozen probes per event. Hotspot families allow repeats; random and nearby controls remain distinct. Generation uses cosine geometry. Output directories must be fresh; commands do not overwrite previous artifacts.

H1/H2 experiment results are separate from these preparation commands. Task 12 progress and the bounded profile are tracked in `../research/todos/task-12.md` and `../research/experiments/glove-task12-setup.md`. Storage costs remain modeled; CPU timings do not establish end-to-end storage latency.
