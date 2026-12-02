"""Independent causal-feature arithmetic and C++ artifact interoperability."""
import csv
import json
import math
from pathlib import Path
import subprocess

import faiss
import numpy as np
import pytest
from vector_cache_harness.artifacts import export_index, file_entry, write_manifest
from vector_cache_harness.index import IVFIndex

CONFIG = dict(profile_query_events=2000, windows=[1,2,3], activity_window=2,
              previous_accesses=2, partner_capacity=2, spatial_neighbors=2, epsilon=1e-12)


def make_index(root, partitions=4, nonempty=3):
    centers = (np.arange(partitions,dtype=np.float32)*10).reshape(-1,1)
    database = centers[:nonempty].copy()
    quantizer = faiss.IndexFlatL2(1)
    quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,1,partitions)
    native.is_trained = True
    native.add(database)
    members = [np.array([p] if p<nonempty else [],dtype=np.int64) for p in range(partitions)]
    index = IVFIndex(database,np.arange(nonempty,dtype=np.uint64),native,centers,
                     members,[12 if p<nonempty else 0 for p in range(partitions)],{'partitions':partitions})
    return export_index(index,root), index


def make_trace(root, ipath, index, queries):
    root.mkdir()
    events, accesses = root/'events.csv', root/'accesses.csv'
    with events.open('w',newline='') as ef, accesses.open('w',newline='') as af:
        ew, aw = csv.writer(ef), csv.writer(af)
        ew.writerow(['query_event_id','query_vector_id','split'])
        aw.writerow(['query_event_id','partition_id','probe_rank','centroid_distance','payload_bytes','vector_count'])
        for event,(split,parts) in enumerate(queries,1):
            ew.writerow([event,event-1,split])
            for rank,p in enumerate(parts,1):
                aw.writerow([event,p,rank,(rank-1)*10,index.payload_bytes[p],len(index.members[p])])
    im = json.loads(ipath.read_text())
    return write_manifest(root,'h1_workload_trace',{'events':file_entry(events),'accesses':file_entry(accesses)},
        {'nprobes':len(queries[0][1]),'row_count':sum(len(p) for _,p in queries),'metric':'squared_l2'},
        {'index':im['artifact_id'],'prepared':im['parents']['prepared']})[0]


def cpp_rows(tmp_path, ipath, tpath, config, name):
    cp = tmp_path/(name+'.json')
    cp.write_text(json.dumps(config))
    out = tmp_path/name
    binary = Path(__file__).resolve().parents[1]/'build/harness-runtime'
    subprocess.run([str(binary),'export-features','--config',str(cp),'--index',str(ipath),
                    '--trace',str(tpath),'--output',str(out)],check=True,capture_output=True,text=True)
    with (out/'features.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def compare_cpp(actual, reference):
    assert len(actual) == len(reference['rows'])
    for c, p in zip(actual,reference['rows']):
        for key in ('query_event_id','partition_id','split_query_index'):
            assert int(c[key]) == p[key]
        assert c['split'] == p['split']
        np.testing.assert_allclose([float(c[k]) for k in reference['feature_names']],p['features'],rtol=0,atol=1e-12)


@pytest.fixture
def trace_fixture(tmp_path):
    ipath,index = make_index(tmp_path/'artifacts')
    queries = [('train',[0,1]),('train',[1,2]),('train',[3,0]),('train',[2,3]),('train',[1,3]),
               ('validation',[0,1]),('validation',[2,3]),('validation',[0,3])]
    tpath = make_trace(tmp_path/'trace',ipath,index,queries)
    return ipath,index,tpath,queries


def test_causal_hand_features_and_cpp_export(tmp_path,trace_fixture):
    ipath,_,tpath,_ = trace_fixture
    actual = cpp_rows(tmp_path,ipath,tpath,CONFIG,'cpp')  # Real missing CLI fails before reference exists.
    from vector_cache_harness.feature_reference import export_reference
    ref = export_reference(ipath,tpath,CONFIG)
    compare_cpp(actual,ref)
    rows = {(r['query_event_id'],r['partition_id']):r for r in ref['rows']}
    first = rows[1,0]['features']
    np.testing.assert_allclose(first,[1,math.log1p(2001),0,0,0,0,math.log1p(12),
        math.log1p(1+12/(100*1048576)*1000),0,0,0,0,0,0,0],rtol=0,atol=1e-12)
    second = rows[2,1]['features']
    np.testing.assert_allclose(second[:6],[0,math.log1p(1),math.log1p(1),math.log1p(1),math.log1p(1),math.log1p(1)],atol=1e-12)
    np.testing.assert_allclose(second[8:],[0,1,0,1,1,1,.5],rtol=0,atol=1e-12)
    assert rows[2,2]['features'][14] == 1  # Excludes current query's p1 update.
    third = rows[3,0]['features']
    np.testing.assert_allclose(third[3:6],[0,math.log1p(1),math.log1p(1)],atol=1e-12)
    assert third[8] == third[10] == 1  # Leading empty probe remains in rank and distance normalization.
    assert third[9] == third[11] == 0
    assert third[12] == third[13] == 1
    assert third[14] == .75
    np.testing.assert_array_equal(rows[6,0]['features'],first)  # Full split reset.
    assert all(r['partition_id'] != 3 for r in ref['rows'])


def test_labels_respect_horizon_and_complete_split_windows(trace_fixture):
    from vector_cache_harness.feature_reference import export_reference,labels_for_rows
    ipath,_,tpath,_ = trace_fixture
    rows = export_reference(ipath,tpath,CONFIG)['rows']
    np.testing.assert_array_equal(labels_for_rows(rows,tpath,horizon=2),[1,1,0,1,0,-1,-1,1,0,-1,-1])


def test_future_suffix_cannot_change_prefix_features(tmp_path,trace_fixture):
    from vector_cache_harness.feature_reference import export_reference
    ipath,index,tpath,queries = trace_fixture
    changed = queries[:3]+[('train',[0,1])]+queries[5:]
    altered = make_trace(tmp_path/'altered',ipath,index,changed)
    before,after = export_reference(ipath,tpath,CONFIG),export_reference(ipath,altered,CONFIG)
    assert before['rows'][:5] == after['rows'][:5]  # Different suffix and total split length.
    compare_cpp(cpp_rows(tmp_path,ipath,altered,CONFIG,'cpp_changed'),after)


def test_bounded_partner_tie_keeps_higher_id_and_empty_partners_never_enter(tmp_path):
    from vector_cache_harness.feature_reference import export_reference
    ipath,index = make_index(tmp_path/'artifacts',partitions=6,nonempty=4)
    tpath = make_trace(tmp_path/'trace',ipath,index,
                       [('train',[0,1,2]),('train',[1,4,5]),('train',[0,4,5])])
    config = CONFIG | {'partner_capacity':1}
    ref = export_reference(ipath,tpath,config)
    compare_cpp(cpp_rows(tmp_path,ipath,tpath,config,'cpp_partners'),ref)
    final = ref['rows'][-1]['features']
    # At query1 p0 retains p2, not p1, on the shared timestamp. Before query3 p2 rate=1/2.
    assert final[12] == final[13] == .5
    assert final[14] == .75


def test_spatial_neighbor_order_uses_sequential_float64_accumulation(tmp_path):
    from vector_cache_harness.feature_reference import export_reference
    centers = np.full((3,128),1000,dtype=np.float32)
    centers[0] = 0
    centers[1,16] = np.float32(1e10)
    centers[2,0] = np.float32(1e10)
    quantizer = faiss.IndexFlatL2(128)
    quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,128,3)
    native.is_trained = True
    native.add(centers)
    index = IVFIndex(centers.copy(),np.arange(3,dtype=np.uint64),native,centers,
        [np.array([p],dtype=np.int64) for p in range(3)],[520]*3,{'partitions':3})
    ipath = export_index(index,tmp_path/'artifacts')
    tpath = make_trace(tmp_path/'trace',ipath,index,[('train',[2]),('train',[0])])
    config = CONFIG | {'spatial_neighbors':1}
    ref = export_reference(ipath,tpath,config)
    # Sequential double sums make p2 nearer to p0. Pairwise NumPy sums tie and
    # would incorrectly select lower-ID p1, whose activity is zero here.
    assert ref['rows'][-1]['features'][14] == 1
    compare_cpp(cpp_rows(tmp_path,ipath,tpath,config,'cpp_spatial_rounding'),ref)
