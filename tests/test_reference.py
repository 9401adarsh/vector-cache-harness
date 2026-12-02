import json
import numpy as np


def test_query_pools_preserve_disjoint_original_ids(tmp_path):
    from vector_cache_harness.reference import write_query_pools
    ids = np.arange(100, 120, dtype=np.uint64)
    path = write_query_pools(ids, [12,4,4], tmp_path/"pools", "prepared-id")
    m = json.loads(path.read_text())
    found = []
    for name, expected in [("train",range(100,112)),("validation",range(112,116)),("test",range(116,120))]:
        actual = np.fromfile(path.parent/m["files"][name]["path"], dtype="<u8")
        assert actual.tolist() == list(expected)
        found.extend(actual.tolist())
    assert len(found) == len(set(found)) == 20


def test_native_exact_reference_resolves_boundary_ties_by_original_id():
    from vector_cache_harness.reference import exact_reference
    x = np.array([[1.],[-1.],[1.],[-1.],[0.]],dtype=np.float32)
    ids = np.array([50,40,30,20,10],dtype=np.uint64)
    found, distances = exact_reference(x, ids, np.array([[0.]],dtype=np.float32), k=3)
    assert found.tolist() == [[10,20,30]]
    assert distances.tolist() == [[0.,1.,1.]]
