"""Cosine artifacts through the same H1 feature and H2 fixed/evolving runtimes."""
import csv
import json
from pathlib import Path
import subprocess
import numpy as np
from vector_cache_harness.artifacts import write_array,write_manifest,file_entry
from vector_cache_harness.feature_reference import export_reference


def cosine_distances(x,q):
    total=np.zeros(len(x),dtype=np.float64)
    for d in range(x.shape[1]):total+=x[:,d].astype(np.float64)*float(q[d])
    return np.clip(1-total,0,2)


def test_cosine_artifact_features_and_actual_search(tmp_path):
    centers=np.array([[1,0],[0,1],[0,0],[-1,0]],dtype=np.float32)
    database=np.repeat(centers[[0,1,3]],10,axis=0)
    ids=np.arange(30,dtype=np.uint64)[::-1].copy()
    q=np.array([[1,0],[0,1],[2**-.5,2**-.5],[-1,0]],dtype=np.float32)
    qids=np.arange(4,dtype=np.uint64)
    prepared=tmp_path/'prepared';prepared.mkdir()
    pp,pid=write_manifest(prepared,'prepared',{
        name:write_array(prepared,name,arr,dtype) for name,arr,dtype in
        [('database',database,'<f4'),('database_ids',ids,'<u8'),('queries',q,'<f4'),('query_ids',qids,'<u8')]},
        {'metric':'cosine','preprocessing':'unit_normalize_float64_then_float32'}, {})
    indexed=tmp_path/'index';indexed.mkdir()
    ip,iid=write_manifest(indexed,'index',{
        'centroids':write_array(indexed,'centroids',centers,'<f4'),
        'offsets':write_array(indexed,'offsets',[0,10,20,20,30],'<u8'),
        'members':write_array(indexed,'members',np.arange(30),'<u8')},
        {'metric':'cosine','type':'IVF_FLAT','partitions':4,'prepared_manifest':'../prepared/manifest.json','excluded_centroid_ids':[2]}, {'prepared':pid})
    pools=tmp_path/'pools';pools.mkdir()
    _,poolid=write_manifest(pools,'query_pools',{
        'train':write_array(pools,'train',[0],'<u8'),
        'validation':write_array(pools,'validation',[1,2,3],'<u8'),
        'test':write_array(pools,'test',[],'<u8')}, {'counts':[1,3,0]}, {'prepared':pid})
    truth=np.asarray([ids[np.lexsort((ids,cosine_distances(database,v)))[:10]] for v in q],dtype=np.uint64)
    ref=tmp_path/'reference';ref.mkdir()
    rp,_=write_manifest(ref,'exact_reference',{
        'query_ids':write_array(ref,'query_ids',qids,'<u8'),
        'neighbor_ids':write_array(ref,'neighbor_ids',truth,'<u8')},
        {'metric':'cosine','k':10}, {'prepared':pid,'query_pools':poolid})
    trace=tmp_path/'trace';trace.mkdir()
    with (trace/'events.csv').open('w',newline='') as ef,(trace/'accesses.csv').open('w',newline='') as af:
        ew,aw=csv.writer(ef),csv.writer(af)
        ew.writerow(['query_event_id','query_vector_id','split'])
        aw.writerow(['query_event_id','partition_id','probe_rank','centroid_distance','payload_bytes','vector_count'])
        for qid,v in enumerate(q):
            ew.writerow([qid+1,qid,'train' if qid==0 else 'validation'])
            ds=cosine_distances(centers,v);ds[2]=np.inf
            for rank,p in enumerate(np.lexsort((np.arange(4),ds))[:2],1):
                aw.writerow([qid+1,int(p),rank,repr(float(ds[p])),160,10])
    tp,_=write_manifest(trace,'h1_workload_trace',{'events':file_entry(trace/'events.csv'),'accesses':file_entry(trace/'accesses.csv')},
        {'metric':'cosine','nprobes':2,'row_count':8,'split_events':[1,3]}, {'prepared':pid,'index':iid,'query_pools':poolid})
    root=Path(__file__).resolve().parents[1]
    features=json.loads((root/'configs/features.json').read_text());fc=tmp_path/'features.json';fc.write_text(json.dumps(features))
    export=tmp_path/'features'
    process=subprocess.run([str(root/'build/harness-runtime'),'export-features','--config',str(fc),'--index',str(ip),'--trace',str(tp),'--output',str(export)],capture_output=True,text=True)
    assert process.returncode==0,process.stderr
    oracle=export_reference(ip,tp,features)
    with (export/'features.csv').open(newline='') as f:actual=list(csv.DictReader(f))
    np.testing.assert_allclose([[float(r[name]) for name in oracle['feature_names']] for r in actual],
                               [r['features'] for r in oracle['rows']],rtol=0,atol=1e-12)
    cfg=dict(total_budget_bytes=1000000,warmup_query_events=1,evaluation_queries=2,probe_counts=[1,2,3],
             lambdas=[0,1],geometric_alphas=[1.5],request_latency_ms=1,bandwidth_MiB_per_second=100,calibration_queries=1,k=10)
    for mode in ['fixed','evolving']:
        settings=cfg.copy()
        if mode=='evolving':settings.update(mode=mode,cache_policies=['lru','tinylfu_lru'],sketch_width=64,sample_multiplier=10,all_partition_checks=3,
            selectors=[dict(strategy='nearest',probes=2,alpha=1,**{'lambda':0}),dict(strategy='cost_aware',probes=2,alpha=1,**{'lambda':0})])
        cp=tmp_path/(mode+'.json');cp.write_text(json.dumps(settings));out=tmp_path/mode
        process=subprocess.run([str(root/'build/harness-h2'),'--config',str(cp),'--index',str(ip),'--trace',str(tp),'--reference',str(rp),'--output',str(out)],capture_output=True,text=True)
        assert process.returncode==0,process.stderr
        result=json.loads((out/('h2.json' if mode=='fixed' else 'evolving.json')).read_text())
        assert result['metric']=='cosine' and result['excluded_centroid_ids']==[2]
        if mode=='fixed':evaluations=[(x['query_vector_id'],e) for x in result['queries'] for e in x['evaluations']]
        else:evaluations=[(x['query_vector_id'],x) for run in result['runs'] for x in run['queries']]
        for qid,e in evaluations:
            assert 2 not in e['selected_partitions']
            rows=np.concatenate([np.arange(0,10) if p==0 else np.arange(10,20) if p==1 else np.arange(20,30) for p in e['selected_partitions']])
            expected=ids[rows[np.lexsort((ids[rows],cosine_distances(database[rows],q[qid])))[:10]]].tolist()
            assert e['returned_ids']==expected
            assert e['recall_at_k']==len(set(expected)&set(truth[qid]))/10
