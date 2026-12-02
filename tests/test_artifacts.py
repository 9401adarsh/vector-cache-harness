import json
import subprocess
from pathlib import Path
import numpy as np
from vector_cache_harness.index import build_index


def test_python_disk_cpp_roundtrip(tmp_path):
    from vector_cache_harness.artifacts import export_index
    x = np.arange(160, dtype=np.float32).reshape(80, 2)
    ids = np.arange(1000, 1080, dtype=np.uint64)[::-1].copy()
    index = build_index(x, ids, partitions=2, seed=7)
    first = export_index(index, tmp_path / "first")
    manifest = export_index(index, tmp_path / "second", prepared_manifest=first.parent.parent / "prepared" / "manifest.json")
    assert not (tmp_path / "second" / "prepared").exists()
    root = Path(__file__).resolve().parents[1]
    binary = root / "build" / "harness-runtime"
    result = subprocess.run([str(binary), "inspect-index", "--index", str(manifest)], check=True, text=True, capture_output=True)
    actual = json.loads(result.stdout)
    assert actual["database"] == x.tolist()
    assert actual["row_ids"] == ids.tolist()
    assert actual["centroids"] == index.centroids.tolist()
    assert actual["members"] == [rows.tolist() for rows in index.members]
    assert actual["payload_bytes"] == index.payload_bytes
    assert actual["rows"] == 80 and actual["dimensions"] == 2
