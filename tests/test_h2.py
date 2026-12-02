"""Actual-search H2 fixture: avoiding a miss can lose all true neighbors."""
import csv
import json
from pathlib import Path
import subprocess

import faiss
import numpy as np
import pytest

from vector_cache_harness.artifacts import export_index, file_entry, write_array, write_manifest
from vector_cache_harness.index import IVFIndex


def h2_fixture(root):
    centers = np.array([-10,10,-11],dtype=np.float32).reshape(-1,1)
    database = np.concatenate([-np.arange(20,30)/10,np.arange(10,20)/10,
                               -np.arange(200,210)/10]).astype(np.float32).reshape(-1,1)
    ids = np.arange(30,dtype=np.uint64)
    queries = np.array([-20,-20,0,5,-5],dtype=np.float32).reshape(-1,1)
    query_ids = np.arange(len(queries),dtype=np.uint64)
    prepared = root/'prepared';prepared.mkdir()
    files = {name:write_array(prepared,name,values,dtype) for name,values,dtype in
             [('database',database,'<f4'),('database_ids',ids,'<u8'),
              ('queries',queries,'<f4'),('query_ids',query_ids,'<u8')]}
    pp,pid = write_manifest(prepared,'prepared',files,{'metric':'squared_l2','preprocessing':'none'}, {})
    quantizer = faiss.IndexFlatL2(1);quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,1,3);native.is_trained=True;native.add(database)
    members = [np.arange(start,start+10,dtype=np.int64) for start in (0,10,20)]
    index = IVFIndex(database,ids,native,centers,members,[120]*3,{'partitions':3})
    ipath = export_index(index,root/'artifacts',prepared_manifest=pp)
    pools = root/'pools';pools.mkdir()
    pool_files = {name:write_array(pools,name,values,'<u8') for name,values in
                  [('train',[0]),('validation',[1,2,3,4]),('test',[])]}
    _,pool_id = write_manifest(pools,'query_pools',pool_files,{'counts':[1,4,0]}, {'prepared':pid})
    reference = root/'reference';reference.mkdir()
    truth = np.array([ids[np.lexsort((ids,np.sum((database.astype(np.float64)-q.astype(np.float64))**2,axis=1)))[:10]]
                      for q in queries],dtype=np.uint64)
    rp,_ = write_manifest(reference,'exact_reference',{
        'query_ids':write_array(reference,'query_ids',query_ids,'<u8'),
        'neighbor_ids':write_array(reference,'neighbor_ids',truth,'<u8')},
        {'metric':'squared_l2','k':10,'splits':['train','validation']},
        {'prepared':pid,'query_pools':pool_id})
    return ipath,rp,index,queries,truth,pid,pool_id


def trace(root, ipath, index, queries, prepared_id, pools_id, last_query=3):
    root.mkdir()
    events,accesses = root/'events.csv',root/'accesses.csv'
    with events.open('w',newline='') as ef, accesses.open('w',newline='') as af:
        ew,aw = csv.writer(ef),csv.writer(af)
        ew.writerow(['query_event_id','query_vector_id','split'])
        aw.writerow(['query_event_id','partition_id','probe_rank','centroid_distance','payload_bytes','vector_count'])
        for event,qid in enumerate([0,1,2,last_query],1):
            ew.writerow([event,qid,'train' if event==1 else 'validation'])
            distances = np.sum((index.centroids.astype(np.float64)-queries[qid].astype(np.float64))**2,axis=1)
            probes = np.lexsort((np.arange(3),distances))[:2]
            for rank,p in enumerate(probes,1):
                aw.writerow([event,int(p),rank,float(distances[p]),120,10])
    return write_manifest(root,'h1_workload_trace',{'events':file_entry(events),'accesses':file_entry(accesses)},
        {'nprobes':2,'row_count':8,'split_events':[1,3],'metric':'squared_l2'},
        {'index':json.loads(ipath.read_text())['artifact_id'],'prepared':prepared_id,'query_pools':pools_id})[0]


def run_h2(root, ipath, tp, rp, name):
    config = dict(total_budget_bytes=1000000,warmup_query_events=1,evaluation_queries=1,
        evaluation_positions=[2],probe_counts=[1,2,3],lambdas=[0,3],geometric_alphas=[1.1,1.5,2],
        request_latency_ms=1,bandwidth_MiB_per_second=100,calibration_queries=1,k=10)
    cp = root/(name+'.json');cp.write_text(json.dumps(config))
    out = root/name
    binary = Path(__file__).resolve().parents[1]/'build/harness-h2'
    result = subprocess.run([str(binary),'--config',str(cp),'--index',str(ipath),
        '--trace',str(tp),'--reference',str(rp),'--output',str(out)],capture_output=True,text=True)
    assert result.returncode == 0,result.stderr
    return json.loads((out/'h2.json').read_text())


def evaluation_key(row):
    return row['strategy'],row['requested_probes'],row.get('lambda'),row.get('alpha')


def test_h2_actual_recall_cost_tradeoff_fixed_snapshot_and_future_causality(tmp_path):
    ip,rp,index,queries,truth,pid,pool_id = h2_fixture(tmp_path)
    tp = trace(tmp_path/'trace',ip,index,queries,pid,pool_id)
    result = run_h2(tmp_path,ip,tp,rp,'h2')
    assert result['status'] == 'complete'
    assert result['payload_capacity_bytes']+result['policy_metadata_bytes'] == result['total_budget_bytes']
    assert len(result['queries']) == 1
    query = result['queries'][0]
    assert (query['query_event_id'],query['query_vector_id'],query['split_query_index']) == (3,2,2)
    assert set(query['snapshot']) == {0,2}  # Validation warmup, before this query's source probes A,B.
    assert query['all_partitions_exact'] is True
    nearest = {e['requested_probes']:e for e in query['evaluations'] if e['strategy']=='nearest'}
    assert set(nearest) == {1,2,3}
    assert nearest[2]['selected_partitions'] == [0,1]
    assert nearest[2]['returned_ids'] == truth[2].tolist()
    assert nearest[2]['recall_at_k'] == 1
    assert nearest[2]['misses'] == 1 and nearest[2]['fetched_bytes'] == 120
    assert nearest[3]['returned_ids'] == truth[2].tolist()
    costly = next(e for e in query['evaluations'] if e['strategy']=='cost_aware' and
                  e['requested_probes']==2 and e['lambda']==3)
    assert set(costly['selected_partitions']) == {0,2}
    assert costly['misses'] == costly['fetched_bytes'] == 0
    assert costly['recall_at_k'] == 0  # Cheaper is not better when all true neighbors disappear.
    for row in query['evaluations']:
        selected = row['selected_partitions']
        assert len(selected) == len(set(selected)) and selected
        positions = np.concatenate([index.members[p] for p in selected])
        distances = np.sum((index.database[positions].astype(np.float64)-queries[2].astype(np.float64))**2,axis=1)
        ids = index.row_ids[positions]
        expected = ids[np.lexsort((ids,distances))[:10]].tolist()
        assert row['returned_ids'] == expected
        assert row['recall_at_k'] == len(set(expected)&set(truth[2].tolist()))/10
        misses = sum(p not in query['snapshot'] for p in selected)
        assert row['misses'] == misses and row['fetched_bytes'] == 120*misses
        assert row['vector_comparisons'] == 10*len(selected)
        assert row['modeled_fetch_cost_ms'] == pytest.approx(misses+row['fetched_bytes']/(100*1048576)*1000)
        assert row['modeled_scan_cost_ms'] >= 0
        assert row['probe_selection_cpu_ns'] >= 0 and row['merge_cpu_ns'] >= 0
        if row['strategy']=='cost_aware' and row['lambda']==0:
            assert selected == nearest[row['requested_probes']]['selected_partitions']
    # Same-sized changed suffix and explicit evaluation position preserve the identical prefix experiment.
    altered = trace(tmp_path/'altered',ip,index,queries,pid,pool_id,last_query=4)
    second = run_h2(tmp_path,ip,altered,rp,'h2_changed')['queries'][0]
    assert second['snapshot'] == query['snapshot']
    assert second['query_event_id'] == query['query_event_id']
    before = {evaluation_key(e):e for e in query['evaluations']}
    after = {evaluation_key(e):e for e in second['evaluations']}
    assert before.keys() == after.keys()
    for key in before:
        for field in ('selected_partitions','returned_ids','recall_at_k','misses','fetched_bytes',
                      'vector_comparisons','modeled_fetch_cost_ms'):
            assert before[key][field] == after[key][field]
