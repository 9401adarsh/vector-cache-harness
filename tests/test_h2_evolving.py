"""Causal H2 replay: independent caches, serial evictions, and actual top-k."""
from collections import OrderedDict
import csv
import json
from pathlib import Path
import subprocess

import faiss
import numpy as np
import pytest

from vector_cache_harness.artifacts import export_index, file_entry, write_array, write_manifest
from vector_cache_harness.index import IVFIndex


def evolving_fixture(root):
    centers=np.array([[0,0],[0,10],[10,0]],dtype=np.float32)
    database=np.concatenate([center+np.column_stack((np.arange(10)*.01,np.arange(10)*.005))
                             for center in centers]).astype(np.float32)
    ids=np.arange(30,dtype=np.uint64)
    queries=np.array([[0,0],[-1,1],[10,-1],[10,-1],[-1,1],[-1,1],[10,-1]],dtype=np.float32)
    query_ids=np.arange(len(queries),dtype=np.uint64)
    prepared=root/'prepared';prepared.mkdir()
    files={name:write_array(prepared,name,values,dtype) for name,values,dtype in
           [('database',database,'<f4'),('database_ids',ids,'<u8'),('queries',queries,'<f4'),('query_ids',query_ids,'<u8')]}
    pp,pid=write_manifest(prepared,'prepared',files,{'metric':'squared_l2','preprocessing':'none'}, {})
    quantizer=faiss.IndexFlatL2(2);quantizer.add(centers)
    native=faiss.IndexIVFFlat(quantizer,2,3);native.is_trained=True;native.add(database)
    members=[np.arange(start,start+10,dtype=np.int64) for start in (0,10,20)]
    index=IVFIndex(database,ids,native,centers,members,[160]*3,{'partitions':3})
    ip=export_index(index,root/'artifacts',prepared_manifest=pp)
    pools=root/'pools';pools.mkdir()
    _,pool_id=write_manifest(pools,'query_pools',{
        'train':write_array(pools,'train',[0],'<u8'),
        'validation':write_array(pools,'validation',query_ids[1:],'<u8'),
        'test':write_array(pools,'test',[],'<u8')}, {'counts':[1,6,0]}, {'prepared':pid})
    truth=np.array([ids[np.lexsort((ids,np.sum((database.astype(np.float64)-q.astype(np.float64))**2,axis=1)))[:10]]
                    for q in queries],dtype=np.uint64)
    reference=root/'reference';reference.mkdir()
    rp,_=write_manifest(reference,'exact_reference',{
        'query_ids':write_array(reference,'query_ids',query_ids,'<u8'),
        'neighbor_ids':write_array(reference,'neighbor_ids',truth,'<u8')},
        {'metric':'squared_l2','k':10,'splits':['train','validation']},
        {'prepared':pid,'query_pools':pool_id})
    trace=root/'trace';trace.mkdir()
    with (trace/'events.csv').open('w',newline='') as ef,(trace/'accesses.csv').open('w',newline='') as af:
        ew,aw=csv.writer(ef),csv.writer(af)
        ew.writerow(['query_event_id','query_vector_id','split'])
        aw.writerow(['query_event_id','partition_id','probe_rank','centroid_distance','payload_bytes','vector_count'])
        for qid,q in enumerate(queries):
            event=qid+1;ew.writerow([event,qid,'train' if qid==0 else 'validation'])
            distance=np.sum((centers.astype(np.float64)-q.astype(np.float64))**2,axis=1)
            for rank,p in enumerate(np.lexsort((np.arange(3),distance))[:2],1):
                aw.writerow([event,int(p),rank,float(distance[p]),160,10])
    tp,_=write_manifest(trace,'h1_workload_trace',{
        'events':file_entry(trace/'events.csv'),'accesses':file_entry(trace/'accesses.csv')},
        {'metric':'squared_l2','nprobes':2,'row_count':14,'split_events':[1,6]},
        {'index':json.loads(ip.read_text())['artifact_id'],'prepared':pid,'query_pools':pool_id})
    return ip,tp,rp,index,queries,truth


def run_evolving(root,ip,tp,rp,policy,name,budget):
    config=dict(mode='evolving',total_budget_bytes=budget,warmup_query_events=1,
                cache_policies=[policy],sketch_width=64,sample_multiplier=10,all_partition_checks=6,
                request_latency_ms=1,bandwidth_MiB_per_second=100,calibration_queries=1,k=10,
                selectors=[dict(strategy='nearest',probes=2,alpha=1,**{'lambda':0}),
                           dict(strategy='cost_aware',probes=2,alpha=1,**{'lambda':0}),
                           dict(strategy='cost_aware',probes=2,alpha=1,**{'lambda':3})])
    cp=root/(name+'.json');cp.write_text(json.dumps(config));out=root/name
    binary=Path(__file__).resolve().parents[1]/'build/harness-h2'
    process=subprocess.run([str(binary),'--config',str(cp),'--index',str(ip),
        '--trace',str(tp),'--reference',str(rp),'--output',str(out)],capture_output=True,text=True)
    assert process.returncode==0,process.stdout+process.stderr
    return json.loads((out/'evolving.json').read_text())


class IndependentCache:
    """Plain OrderedDict oracle; TinyLFU has independent Python hash/counter arithmetic."""
    def __init__(self,policy,sample_size):
        self.sample_size=sample_size
        self.policy=policy;self.resident=OrderedDict();self.counts=[[0]*64 for _ in range(4)];self.observed=0

    def frequency(self,p):
        return min(self.counts[row][self.slot(p,row)] for row in range(4))

    @staticmethod
    def slot(p,row):
        salts=(0x9e3779b97f4a7c15,0xd1b54a32d192ed03,0x94d049bb133111eb,0x8538ecb5bd456ea3)
        mask=(1<<64)-1;x=p^salts[row]
        x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
        x=((x^(x>>27))*0x94d049bb133111eb)&mask
        x^=x>>31
        return x&63

    def access(self,p):
        if self.policy=='tinylfu_lru':
            if self.observed==self.sample_size:
                self.counts=[[value//2 for value in row] for row in self.counts];self.observed=0
            for row in range(4):
                slot=self.slot(p,row);self.counts[row][slot]=min(15,self.counts[row][slot]+1)
            self.observed+=1
        if p in self.resident:
            self.resident.move_to_end(p);return True,False,[]
        victims=[]
        if len(self.resident)==2:
            victim=next(iter(self.resident))
            if self.policy=='tinylfu_lru' and self.frequency(p)<=self.frequency(victim):
                return False,False,[]
            victims=[victim];del self.resident[victim]
        self.resident[p]=None
        return False,True,victims


@pytest.mark.parametrize('policy',['lru','tinylfu_lru'])
def test_evolving_h2_own_cache_serial_fetches_and_actual_results(tmp_path,policy):
    ip,tp,rp,index,queries,truth=evolving_fixture(tmp_path)
    # Measure this policy's fixed metadata, then leave exactly two partitions of payload.
    sizing=run_evolving(tmp_path,ip,tp,rp,policy,'sizing',1000000)
    metadata={r['policy_metadata_bytes'] for r in sizing['runs']};assert len(metadata)==1
    budget=metadata.pop()+320
    result=run_evolving(tmp_path,ip,tp,rp,policy,'pressure',budget)
    assert result['status']=='complete' and result['mode']=='evolving' and result['final_test_used'] is False
    assert result['validation_queries']==6 and len(result['query_measurements'])==6
    assert all(q['all_partitions_exact'] is True for q in result['query_measurements'])
    bykind={(r['strategy'],r['lambda']):r for r in result['runs']}
    nearest=bykind['nearest',0];zero=bykind['cost_aware',0];biased=bykind['cost_aware',3]
    causal_fields=('query_event_id','query_vector_id','split_query_index','pre_snapshot','post_snapshot',
                   'selected_partitions','returned_ids','recall_at_k','hits','misses','fetched_bytes',
                   'admissions','evicted_partitions','payload_before_bytes','payload_after_bytes')
    for a,b in zip(nearest['queries'],zero['queries']):
        assert all(a[field]==b[field] for field in causal_fields)
    assert any(set(a['post_snapshot'])!=set(b['post_snapshot'])
               for a,b in zip(nearest['queries'],biased['queries']))
    assert any(set(a['pre_snapshot'])!=set(b['pre_snapshot'])
               for a,b in zip(nearest['queries'],biased['queries']))
    if policy=='lru':
        second=nearest['queries'][1]
        assert set(second['pre_snapshot'])=={0,1} and second['selected_partitions']==[2,0]
        assert second['misses']==2 and second['fetched_bytes']==320
        assert second['evicted_partitions']==[0,1]  # A was resident at arrival but evicted before its scan.
    for run in result['runs']:
        assert run['payload_capacity_bytes']==320
        assert run['policy_metadata_bytes']+320==budget
        assert run['queries'][0]['pre_snapshot']==[]  # Training calibration never warms online caches.
        oracle=IndependentCache(policy,run.get('sample_size',0));peak=0
        if policy=='tinylfu_lru': assert run['sample_size']==20
        for position,row in enumerate(run['queries'],1):
            assert row['split_query_index']==position and row['query_vector_id']==position
            assert set(row['pre_snapshot'])==set(oracle.resident)
            assert row['payload_before_bytes']==len(oracle.resident)*160
            selected=row['selected_partitions'];hits=admissions=0;victims=[];query_peak=len(oracle.resident)*160
            distances=np.sum((index.centroids.astype(np.float64)-queries[position].astype(np.float64))**2,axis=1)
            assert selected==sorted(selected,key=lambda p:(distances[p],p))
            for p in selected:
                hit,admitted,evicted=oracle.access(p)
                hits+=hit;admissions+=admitted;victims.extend(evicted)
                query_peak=max(query_peak,len(oracle.resident)*160)
            peak=max(peak,query_peak)
            assert row['hits']==hits and row['misses']==len(selected)-hits
            assert row['fetched_bytes']==(len(selected)-hits)*160
            assert row['admissions']==admissions and row['evicted_partitions']==victims
            assert set(row['post_snapshot'])==set(oracle.resident)
            assert row['payload_after_bytes']==len(oracle.resident)*160
            assert row['peak_resident_payload_bytes']==query_peak
            assert row['residency_hhi']==pytest.approx(1/len(oracle.resident) if oracle.resident else 0)
            positions=np.concatenate([index.members[p] for p in selected])
            ds=np.sum((index.database[positions].astype(np.float64)-queries[position].astype(np.float64))**2,axis=1)
            ids=index.row_ids[positions];expected=ids[np.lexsort((ids,ds))[:10]].tolist()
            assert row['returned_ids']==expected
            assert row['recall_at_k']==len(set(expected)&set(truth[position].tolist()))/10
            assert row['vector_comparisons']==10*len(selected)
            assert row['local_topk_entries_merged']==10*len(selected)
            assert row['modeled_fetch_cost_ms']==pytest.approx(row['misses']+row['fetched_bytes']/1048576/100*1000)
        assert run['peak_resident_payload_bytes']==peak<=320
