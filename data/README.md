# Download and prepare data

Run from the repository root after [installing dependencies](../README.md). Downloads, prepared arrays and indexes are not included in Git. Output directories must be new.

| Dataset | Corpus | Query pool | Distance |
|---|---|---|---|
| SIFT1M TexMex | 1,000,000 × 128 | 10,000 × 128 | Squared L2, no normalization or square root |
| GloVe-100 angular benchmark | 1,183,514 × 100 | 10,000 × 100 | Cosine after unit normalization |

## GloVe-100

Use this exact benchmark, not another GloVe corpus.

```sh
mkdir -p data/raw/glove100
curl -fL --connect-timeout 20 --retry 2 \
  https://ann-benchmarks.com/glove-100-angular.hdf5 \
  -o data/raw/glove100/glove-100-angular.hdf5.part
```

Only after a successful download:

```sh
mv data/raw/glove100/glove-100-angular.hdf5.part data/raw/glove100/glove-100-angular.hdf5
shasum -a 256 data/raw/glove100/glove-100-angular.hdf5
```

The study download was 485,413,888 bytes, SHA-256 `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4`. This is a recorded acquisition hash, not a provider-published checksum. Investigate mismatches before proceeding.

```sh
.venv/bin/python -m vector_cache_harness.data \
  --dataset glove100 \
  --source data/raw/glove100/glove-100-angular.hdf5 \
  --output data/prepared/glove100-angular
```

HDF5 `train` supplies the corpus; `test` supplies the candidate queries. Research train/validation/test query pools are created later. Provider neighbor lists are not used as ground truth.

Preparation rejects nonfinite values, normalizes nonzero vectors using float64 norms, then stores float32 values. Zero vectors are excluded with original IDs recorded in `exclusions.json`. Centroids are normalized during index construction. Cosine scoring uses `clamp(1 - dot, 0, 2)`; zero/empty centroids are excluded from probing. Ties use partition ID for centroids and original row ID for vectors.

Next: follow [the standalone experiment workflow](../docs/running-experiments.md) to build the index, compute exact validation answers and run H1/H2.

## SIFT1M

```sh
mkdir -p data/raw
curl -fL --connect-timeout 20 --retry 2 \
  ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz \
  -o data/raw/sift.tar.gz.part
```

Only after success, rename and inspect the archive before extraction:

```sh
mv data/raw/sift.tar.gz.part data/raw/sift.tar.gz
shasum -a 256 data/raw/sift.tar.gz
tar -tzf data/raw/sift.tar.gz
tar -xzf data/raw/sift.tar.gz -C data/raw
```

Expected files:

| File | Purpose |
|---|---|
| `sift_base.fvecs` | Searchable corpus |
| `sift_query.fvecs` | Candidate query vectors |
| `sift_learn.fvecs` | Separate centroid-training vectors |
| `sift_groundtruth.ivecs` | Provider neighbor IDs; not used as our exact reference |

An fvecs row stores an int32 dimension followed by float32 values. These are not plain float matrices.

The SIFT adapter requires an acquisition record. This command checks the study's recorded hashes and writes that record without overwriting an existing one:

```sh
.venv/bin/python - <<'PYTHON'
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
root = Path('data/raw')
expected = {
 'sift.tar.gz': '92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a',
 'sift_base.fvecs': '21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816',
 'sift_query.fvecs': 'f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc',
 'sift_learn.fvecs': '331bc82b6a0e89465776a3ba0c2113e0bd0cceaa014ec3ed639bc8b981af72ea',
 'sift_groundtruth.ivecs': '2b71de0a8d5a83e6a84eec3e23fb8b611d8801dd9b3a6cd62f070ab65ea65f4f'}
files = {}
for name, checksum in expected.items():
    path = root / name if name.endswith('.gz') else root / 'sift' / name
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != checksum:
        raise ValueError(f'Investigate source mismatch: {path}')
    files[name] = {'sha256': actual, 'bytes': path.stat().st_size}
record = {
    'source': 'ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz',
    'fallback_used': False, 'archive': files.pop('sift.tar.gz'),
    'files': files, 'checked_at_utc': datetime.now(timezone.utc).isoformat()}
with (root / 'sift-acquisition.json').open('x') as f:
    json.dump(record, f, indent=2)
PYTHON

.venv/bin/python -m vector_cache_harness.data \
  --source data/raw/sift --output data/prepared/sift1m-texmex

.venv/bin/python -m vector_cache_harness.build \
  --prepared data/prepared/sift1m-texmex/manifest.json \
  --output data/indexes/sift1m-ivf256-seed0 \
  --partitions 256 --seed 0 --learning-source learn
```

The builder learns centroids from the separate learning file, then assigns the corpus. Use `--learning-source database` to learn from corpus vectors instead; record that choice. Queries do not train the index.

If primary acquisition fails, the declared alternative is `https://ann-benchmarks.com/sift-128-euclidean.hdf5`, but **the SIFT HDF5 adapter is not implemented**. Do not pass it to the fvecs loader or silently substitute data. Record any future fallback and preprocessing changes.

## Prepared artifacts and query pools

Both adapters write the same layout: little-endian float32 vectors, uint64 original IDs and a JSON manifest with shapes, source hashes and metric conventions. GloVe also records exclusions. Source values and dimensions remain dataset-specific; downstream modules consume the common layout.

The index stores centroids, partition offsets, member row positions and a native Faiss index. Prepared data is referenced, not copied into every index. Partition sizes may differ.

`vector_cache_harness.reference` creates disjoint query pools and exact top-10 answers under the declared metric and tie rules. Final-test answers are not required for development runs. The [workflow](../docs/running-experiments.md) shows validation-only generation and workload creation without external repository files.

For a standalone SIFT run, use the same workflow with SIFT paths, `--learning-source learn`, and H2 budget `26000000`. Its workload generated directly on IVF256 will differ from the report's SIFT streams, whose regions were generated with IVF64 before retracing on IVF256.
