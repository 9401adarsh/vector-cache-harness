import numpy as np


from vector_cache_harness.index import build_index


def fixture():
    x = np.arange(160, dtype=np.float32).reshape(80, 2)
    ids = np.arange(1000, 1080, dtype=np.uint64)[::-1].copy()
    return x, ids


def test_every_database_row_belongs_once_and_payload_matches():
    build = build_index
    x, ids = fixture()
    index = build(x, ids, partitions=2, seed=7)
    members = np.concatenate(index.members)
    np.testing.assert_array_equal(np.sort(members), np.arange(80))
    assert sum(index.payload_bytes) == 80 * (2 * 4 + 8)
    for p, rows in enumerate(index.members):
        assert index.payload_bytes[p] == len(rows) * 16


def test_probes_use_distance_then_partition_id():
    build = build_index
    x, ids = fixture()
    index = build(x, ids, partitions=2, seed=7)
    query = (index.centroids[0] + index.centroids[1]) / 2
    expected = sorted(range(2), key=lambda p: (sum((float(a)-float(b))**2 for a,b in zip(query,index.centroids[p])), p))
    assert index.probes(query, 2).tolist() == expected


def test_all_partitions_equal_independent_exact_top10_with_id_ties():
    build = build_index
    x = np.repeat(np.arange(40, dtype=np.float32), 2).reshape(80, 1)
    ids = np.arange(200, 280, dtype=np.uint64)[::-1].copy()
    index = build(x, ids, partitions=2, seed=7)
    for query in [np.array([12.5], dtype=np.float32), np.array([0], dtype=np.float32)]:
        expected = sorted(zip(ids.tolist(), x[:,0].tolist()), key=lambda item: ((item[1]-float(query[0]))**2,item[0]))[:10]
        actual_ids, scores = index.search(query, nprobes=2, k=10)
        assert actual_ids.tolist() == [i for i,v in expected]
        np.testing.assert_allclose(scores, [(v-float(query[0]))**2 for i,v in expected], rtol=0, atol=0)


def test_chunked_exact_search_keeps_original_id_ties_across_chunks():
    from vector_cache_harness.verify import exact_topk
    x = np.array([[1.], [-1.], [2.], [-1.], [0.]], dtype=np.float32)
    ids = np.array([50, 40, 30, 20, 10], dtype=np.uint64)
    found, scores = exact_topk(x, ids, np.array([0.]), k=3, chunk_rows=2)
    assert found.tolist() == [10, 20, 40]
    assert scores.tolist() == [0., 1., 1.]
