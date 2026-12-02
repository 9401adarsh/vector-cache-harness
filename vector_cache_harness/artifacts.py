"""Portable little-endian arrays and hashed v1 manifests."""
import hashlib
import json
from pathlib import Path
import platform
import os
import faiss
import numpy as np


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_entry(path):
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def write_array(root, name, value, dtype):
    array = np.asarray(value, dtype=dtype, order="C")
    path = root / (name + ".bin")
    array.tofile(path)
    return file_entry(path) | {"dtype": dtype, "shape": list(array.shape)}


def write_manifest(root, kind, files, settings, parents):
    manifest = {"schema_version": 1, "kind": kind, "parents": parents,
                "settings": settings, "files": files,
                "producer": {"implementation": "h1-slice-v1", "python": platform.python_version(),
                             "numpy": np.__version__, "faiss": faiss.__version__}}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    manifest["artifact_id"] = hashlib.sha256(encoded).hexdigest()
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    return path, manifest["artifact_id"]


def load_manifest(path):
    path = Path(path)
    m = json.loads(path.read_text())
    body = dict(m)
    artifact_id = body.pop("artifact_id")
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if m["schema_version"] != 1 or hashlib.sha256(encoded).hexdigest() != artifact_id:
        raise ValueError("Manifest identity/version mismatch")
    for entry in m["files"].values():
        file = path.parent / entry["path"]
        if file.stat().st_size != entry["bytes"] or digest(file) != entry["sha256"]:
            raise ValueError(f"Artifact size/hash mismatch: {file}")
    return m


def load_array(manifest_path, manifest, role):
    e = manifest["files"][role]
    dtype = np.dtype(e["dtype"])
    if int(np.prod(e["shape"])) * dtype.itemsize != e["bytes"]:
        raise ValueError("Array shape/length mismatch")
    return np.memmap(Path(manifest_path).parent/e["path"], dtype=dtype, mode="r", shape=tuple(e["shape"]))


def export_index(index, output, prepared_manifest=None):
    """Export index arrays, referencing existing prepared data when supplied."""
    metric=index.build_settings.get('metric','squared_l2')
    root = Path(output)
    indexed = root / "index"
    if prepared_manifest is None:
        prepared = root / "prepared"
        prepared.mkdir(parents=True, exist_ok=False)
        files = {"database": write_array(prepared, "database", index.database, "<f4"),
                 "database_ids": write_array(prepared, "database_ids", index.row_ids, "<u8")}
        prepared_manifest, parent_id = write_manifest(prepared, "prepared", files,
            {"metric": metric, "preprocessing": "unit_float32_caller_supplied" if metric=="cosine" else "none", "source": "caller_supplied_arrays", "query_pool": "not_exported_in_index_slice"}, {})
    else:
        prepared_manifest = Path(prepared_manifest)
        parent = load_manifest(prepared_manifest)
        if parent["kind"] != "prepared" or parent["settings"]["metric"] != metric:
            raise ValueError("Incompatible prepared source")
        for role, values in [("database", index.database), ("database_ids", index.row_ids)]:
            saved = load_array(prepared_manifest, parent, role)
            if saved.shape != values.shape:
                raise ValueError("Prepared data shape does not match index")
            for start in range(0, len(saved), 10000):
                if not np.array_equal(saved[start:start+10000], values[start:start+10000]):
                    raise ValueError("Prepared values/IDs do not match index")
        parent_id = parent["artifact_id"]
    indexed.mkdir(parents=True, exist_ok=False)
    offsets = np.cumsum([0]+[len(rows) for rows in index.members], dtype=np.uint64)
    files = {"centroids": write_array(indexed, "centroids", index.centroids, "<f4"),
             "offsets": write_array(indexed, "offsets", offsets, "<u8"),
             "members": write_array(indexed, "members", np.concatenate(index.members), "<u8")}
    native_path = indexed / "index.faiss"
    faiss.write_index(index.native, str(native_path))
    files["faiss_index"] = file_entry(native_path)
    return write_manifest(indexed, "index", files,
        index.build_settings | {"metric": metric, "type": "IVF_FLAT", "prepared_manifest": os.path.relpath(Path(prepared_manifest).resolve(), indexed.resolve())},
        {"prepared": parent_id})[0]
