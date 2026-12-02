"""Learned-cache decisions checked against independent causal features and list-based eviction."""
import json
import math
from pathlib import Path
import subprocess

import faiss
import numpy as np
import pytest

from vector_cache_harness.artifacts import digest, export_index
from vector_cache_harness.feature_reference import FEATURE_NAMES, export_reference
from vector_cache_harness.index import IVFIndex
from test_features import CONFIG, make_index, make_trace


def probabilities(reference, model):
    result = []
    for row in reference['rows']:
        z = model['intercept']
        for value,mean,scale,weight in zip(row['features'],model['means'],model['scales'],model['weights']):
            z += ((value-mean)/scale)*weight
        p = 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))
        result.append(p)
    return result


def oracle(reference, model, payloads, budget, half_life=100, latency=1, bandwidth=100):
    """Tentative list eviction; cache decisions never alter the independent feature rows."""
    resident, split, decisions = {}, None, []
    for row, probability in zip(reference['rows'],probabilities(reference,model)):
        if row['split'] != split:
            resident, split = {}, row['split']
        p, t = row['partition_id'], row['split_query_index']
        size = payloads[p]
        unit_cost = (latency+size/1048576/bandwidth*1000)/size
        candidate = dict(probability=probability,unit_cost=unit_cost,last=t,size=size)
        hit, admitted, evicted = p in resident, False, []
        if hit:
            resident[p] = candidate
        elif size <= budget:
            tentative = resident | {p:candidate}
            victims = []
            while sum(entry['size'] for entry in tentative.values()) > budget:
                def key(partition):
                    e = tentative[partition]
                    score = e['probability']*e['unit_cost']*math.exp2(-(t-e['last'])/half_life)
                    return (score, 0 if partition == p else 1, e['last'], partition)
                victim = min(tentative,key=key)
                victims.append(victim)
                del tentative[victim]
            if p in tentative:
                resident, admitted, evicted = tentative, True, victims
            # Candidate removal rolls back every tentative resident eviction.
        decisions.append(dict(query_event_id=row['query_event_id'],partition_id=p,split=split,
            probability=probability,hit=hit,admitted=admitted,evicted=evicted,
            resident_payload_bytes=sum(e['size'] for e in resident.values())))
    return decisions


def assert_decisions(actual, expected):
    assert len(actual) == len(expected)
    for a,e in zip(actual,expected):
        assert a['probability'] == pytest.approx(e['probability'],abs=1e-12,rel=0)
        assert {k:a[k] for k in e if k != 'probability'} == {k:v for k,v in e.items() if k != 'probability'}


def model_file(root, ipath, feature_config, policy, zero_extra=False, constant=False):
    columns = 8 if policy == 'history_prediction' else 15
    weights = [0.0]*columns
    if not constant:
        weights[:3] = [-.3,-.2,.4]
        if columns == 15 and not zero_extra:
            weights[8],weights[12],weights[14] = -.5,.7,.2
    model = dict(schema_version=1,feature_schema='h1_features_v1',feature_names=FEATURE_NAMES[:columns],
        transforms=['already_applied']*columns,means=[0.0]*columns,scales=[1.0]*columns,
        weights=weights,intercept=.1,
        training_provenance=dict(index_id=json.loads(ipath.read_text())['artifact_id'],
            feature_config_sha256=digest(feature_config),trace_id='independent-fixture-training'))
    path = root/(policy+'-model.json')
    path.write_text(json.dumps(model))
    return path, model


def replay(root, ipath, tpath, feature_config, model_path, policy, budget, name, total=False):
    config = dict(policy=policy,model_path=str(model_path.resolve()),
        feature_config_path=str(feature_config.resolve()),aging_half_life_queries=100,
        audit_decisions=True,warmup_query_events=1,request_latency_ms=1,bandwidth_MiB_per_second=100)
    config['total_budget_bytes' if total else 'payload_budget_bytes'] = budget
    cp = root/(name+'.json'); cp.write_text(json.dumps(config))
    out = root/name
    binary = Path(__file__).resolve().parents[1]/'build/harness-runtime'
    run = subprocess.run([str(binary),'replay','--config',str(cp),'--index',str(ipath),
        '--trace',str(tpath),'--output',str(out)],capture_output=True,text=True)
    assert run.returncode == 0, run.stderr
    return json.loads((out/'metrics.json').read_text())


@pytest.fixture
def learned_fixture(tmp_path):
    centers = np.array([0,10,20,30],dtype=np.float32).reshape(-1,1)
    database = np.array([-1,1,9,10,11,20],dtype=np.float32).reshape(-1,1)
    quantizer = faiss.IndexFlatL2(1); quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,1,4); native.is_trained=True; native.add(database)
    index = IVFIndex(database,np.arange(6,dtype=np.uint64),native,centers,
        [np.array([0,1]),np.array([2,3,4]),np.array([5]),np.array([],dtype=np.int64)],
        [24,36,12,0],{'partitions':4})
    ipath = export_index(index,tmp_path/'artifacts')
    queries = [('train',[0,1]),('train',[2,1]),('train',[0,2]),('train',[1,3]),
               ('train',[0,1]),('validation',[0,1]),('validation',[2,0])]
    tpath = make_trace(tmp_path/'trace',ipath,index,queries)
    fp = tmp_path/'feature-config.json';fp.write_text(json.dumps(CONFIG))
    return ipath,index,tpath,queries,fp


@pytest.mark.parametrize('policy',['history_prediction','ivf_prediction'])
def test_online_learned_decisions_match_independent_oracle_and_controls(tmp_path,learned_fixture,policy):
    ipath,index,tpath,queries,fp = learned_fixture
    mp,model = model_file(tmp_path,ipath,fp,policy)
    reference = export_reference(ipath,tpath,CONFIG)
    result = replay(tmp_path,ipath,tpath,fp,mp,policy,60,'diagnostic')
    assert_decisions(result['decisions'],oracle(reference,model,index.payload_bytes,60))
    assert result['metadata_accounted'] is False
    assert any(d['evicted'] for d in result['decisions'])
    metadata = result['policy_metadata_bytes']
    for name,capacity in [('zero',0),('partial',60),('full',sum(index.payload_bytes))]:
        checked = replay(tmp_path,ipath,tpath,fp,mp,policy,metadata+capacity,name,total=True)
        assert checked['metadata_accounted'] is True
        assert checked['payload_capacity_bytes'] == capacity
        assert checked['policy_metadata_bytes'] == metadata
        assert_decisions(checked['decisions'],oracle(reference,model,index.payload_bytes,capacity))
        for windows in checked['splits'].values():
            for metrics in windows.values():
                assert metrics['peak_total_cache_bytes'] == metadata+metrics['peak_resident_payload_bytes']
                assert metrics['peak_total_cache_bytes'] <= metadata+capacity
                if name == 'zero':
                    assert metrics['hits'] == metrics['evictions'] == metrics['peak_resident_payload_bytes'] == 0
                if name == 'full':
                    assert metrics['evictions'] == 0
        if name == 'full':
            assert checked['splits']['train']['cold']['fetched_bytes'] == sum(index.payload_bytes)
            assert checked['splits']['validation']['cold']['fetched_bytes'] == sum(index.payload_bytes)
    # Validation's first query must start with empty cache AND history.
    first = result['decisions'][:2]
    reset = [d for d in result['decisions'] if d['split']=='validation'][:2]
    for a,b in zip(first,reset):
        assert a['probability'] == b['probability']
        assert not b['hit']
    altered = make_trace(tmp_path/'altered',ipath,index,queries[:3]+[('train',[2,3])]+queries[5:])
    modified = replay(tmp_path,ipath,altered,fp,mp,policy,60,'changed_suffix')
    prefix = [d for d in result['decisions'] if d['query_event_id']<=3]
    assert [d for d in modified['decisions'] if d['query_event_id']<=3] == prefix


def test_zero_extra_coefficients_give_identical_cache_decisions(tmp_path,learned_fixture):
    ipath,index,tpath,_,fp = learned_fixture
    runs = []
    for policy in ('history_prediction','ivf_prediction'):
        mp,model = model_file(tmp_path,ipath,fp,policy,zero_extra=True)
        result = replay(tmp_path,ipath,tpath,fp,mp,policy,60,policy)
        assert_decisions(result['decisions'],oracle(export_reference(ipath,tpath,CONFIG),model,index.payload_bytes,60))
        runs.append(result)
    assert runs[0]['decisions'] == runs[1]['decisions']
    # This isolates decisions at equal payload allowance, not a same-total-memory policy comparison.
    assert all(r['metadata_accounted'] is False for r in runs)


def test_equal_priority_rejects_incoming_candidate(tmp_path):
    ipath,index = make_index(tmp_path/'artifacts',partitions=3,nonempty=3)
    tpath = make_trace(tmp_path/'trace',ipath,index,[('train',[0,1]),('train',[2,1])])
    fp = tmp_path/'feature-config.json';fp.write_text(json.dumps(CONFIG))
    mp,model = model_file(tmp_path,ipath,fp,'history_prediction',constant=True)
    result = replay(tmp_path,ipath,tpath,fp,mp,'history_prediction',12,'tie')
    assert_decisions(result['decisions'],oracle(export_reference(ipath,tpath,CONFIG),model,index.payload_bytes,12))
    assert result['decisions'][0]['admitted'] is True
    assert result['decisions'][1]['admitted'] is False
    assert result['decisions'][1]['evicted'] == []
    assert result['decisions'][1]['resident_payload_bytes'] == 12


def test_geometry12_replay_matches_independent_prefix_and_reduces_memory(tmp_path, learned_fixture):
    ipath,index,tpath,queries,fp = learned_fixture
    mp,full = model_file(tmp_path,ipath,fp,'ivf_prediction')
    # Different geometry weights make the reduced-model probability observable.
    model = dict(full)
    for key in ('feature_names','transforms','means','scales','weights'):
        model[key] = full[key][:12]
    model['weights'][8:12] = [-.5,.2,-.7,.4]
    reduced_path=tmp_path/'geometry12-model.json'
    reduced_path.write_text(json.dumps(model))
    reduced = replay(tmp_path,ipath,tpath,fp,reduced_path,'ivf_prediction',60,'geometry12')
    reference=export_reference(ipath,tpath,CONFIG)
    assert_decisions(reduced['decisions'],oracle(reference,model,index.payload_bytes,60))
    expanded=replay(tmp_path,ipath,tpath,fp,mp,'ivf_prediction',60,'full15')
    hp,hm=model_file(tmp_path,ipath,fp,'history_prediction')
    history=replay(tmp_path,ipath,tpath,fp,hp,'history_prediction',60,'history8')
    assert history['feature_metadata_bytes'] < reduced['feature_metadata_bytes'] < expanded['feature_metadata_bytes']
    total=replay(tmp_path,ipath,tpath,fp,reduced_path,'ivf_prediction',reduced['policy_metadata_bytes']+60,'geometry12-total',total=True)
    assert total['payload_capacity_bytes'] == 60
    assert_decisions(total['decisions'],reduced['decisions'])
