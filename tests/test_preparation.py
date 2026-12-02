import json
import struct
import numpy as np


def test_fvecs_roles_preserve_values_ids_and_source_identity(tmp_path):
    from vector_cache_harness.data import prepare_fvecs
    values = {"database": [[0., 2., 3.], [4., 5., 6.]],
              "queries": [[9., 8., 7.]], "learn": [[6., 5., 4.], [3., 2., 1.]]}
    sources = {}
    for role, rows in values.items():
        path = tmp_path / (role + ".fvecs")
        with path.open("wb") as f:
            for row in rows:
                f.write(struct.pack("<i3f", 3, *row))
        sources[role] = path
    manifest_path = prepare_fvecs(sources, tmp_path/"prepared", {"dataset_id": "synthetic"})
    manifest = json.loads(manifest_path.read_text())
    for role, expected in values.items():
        entry = manifest["files"][role]
        actual = np.fromfile(manifest_path.parent/entry["path"], dtype="<f4").reshape(entry["shape"])
        np.testing.assert_array_equal(actual, expected)
        id_role = "database_ids" if role == "database" else "query_ids" if role == "queries" else "learn_ids"
        ids = np.fromfile(manifest_path.parent/manifest["files"][id_role]["path"], dtype="<u8")
        np.testing.assert_array_equal(ids, np.arange(len(expected)))
        assert manifest["settings"]["sources"][role]["sha256"]
    assert manifest["settings"]["metric"] == "squared_l2"
    assert manifest["settings"]["preprocessing"] == "none"
    assert manifest["settings"]["source_identity"] == {"dataset_id": "synthetic"}
