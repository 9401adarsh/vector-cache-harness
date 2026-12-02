"""Online tree inference and learned-cache decisions against independent Python oracles."""
import json
from pathlib import Path
import subprocess

import pytest

from vector_cache_harness.artifacts import digest
from vector_cache_harness.feature_reference import FEATURE_NAMES, export_reference
from test_features import CONFIG, make_trace
from test_learned_replay import learned_fixture, oracle, assert_decisions


def stump(feature, threshold, left_value, right_value):
    return {'nodes':[
        dict(value=0.0,feature_idx=feature,num_threshold=threshold,left=1,right=2,is_leaf=False),
        dict(value=left_value,feature_idx=0,num_threshold=0.0,left=0,right=0,is_leaf=True),
        dict(value=right_value,feature_idx=0,num_threshold=0.0,left=0,right=0,is_leaf=True)]}


def tree_model(root, ipath, feature_config, policy):
    count = 8 if policy == 'history_prediction' else 15
    # Values are already-scaled additive logit contributions, as in exported HGB trees.
    trees = [stump(0,.5,.4,-.8),stump(2,.5,-.1,.3)]
    if count == 15:
        trees.append(stump(8,.5,.35,-.25))
    model = dict(schema_version=1,model_family='hist_gradient_boosting',feature_schema='h1_features_v1',
        feature_names=FEATURE_NAMES[:count],transforms=['already_applied']*count,
        baseline_logit=.2,trees=trees,
        training_provenance=dict(index_id=json.loads(ipath.read_text())['artifact_id'],
            feature_config_sha256=digest(feature_config),trace_id='independent-fixture-training'))
    path = root/(policy+'-trees.json');path.write_text(json.dumps(model))
    return path, model


def reference_logits(reference, model):
    values = []
    for row in reference['rows']:
        logit = model['baseline_logit']
        for tree in model['trees']:
            node = tree['nodes'][0]
            while not node['is_leaf']:
                side = 'left' if row['features'][node['feature_idx']] <= node['num_threshold'] else 'right'
                node = tree['nodes'][node[side]]
            logit += node['value']
        values.append(logit)
    return values


def expected_decisions(reference, model, payloads, capacity):
    # Feed independently traversed logits through the established sigmoid/cache oracle.
    logits = reference_logits(reference,model)
    logit_rows = {'rows':[row | {'features':[z]} for row,z in zip(reference['rows'],logits)]}
    identity_logistic = dict(intercept=0.0,means=[0.0],scales=[1.0],weights=[1.0])
    return oracle(logit_rows,identity_logistic,payloads,capacity)


def run_tree(root, ipath, tpath, feature_config, model_path, policy, allowance, name, total=False):
    config = dict(policy=policy,model_family='hist_gradient_boosting',model_path=str(model_path.resolve()),
        feature_config_path=str(feature_config.resolve()),aging_half_life_queries=100,audit_decisions=True,
        warmup_query_events=1,request_latency_ms=1,bandwidth_MiB_per_second=100)
    config['total_budget_bytes' if total else 'payload_budget_bytes'] = allowance
    path = root/(name+'.json');path.write_text(json.dumps(config))
    output = root/name
    binary = Path(__file__).resolve().parents[1]/'build/harness-runtime'
    result = subprocess.run([str(binary),'replay','--config',str(path),'--index',str(ipath),
        '--trace',str(tpath),'--output',str(output)],text=True,capture_output=True)
    assert result.returncode == 0,result.stderr
    return json.loads((output/'metrics.json').read_text())


@pytest.mark.parametrize('policy',['history_prediction','ivf_prediction'])
def test_tree_online_probabilities_cache_controls_and_future_invariance(tmp_path, learned_fixture, policy):
    ipath,index,tpath,queries,fp = learned_fixture
    mp,model = tree_model(tmp_path,ipath,fp,policy)
    reference = export_reference(ipath,tpath,CONFIG)
    output = run_tree(tmp_path,ipath,tpath,fp,mp,policy,60,'tree_diagnostic')
    expected = expected_decisions(reference,model,index.payload_bytes,60)
    assert_decisions(output['decisions'],expected)
    assert output['metadata_accounted'] is False
    assert any(d['evicted'] for d in expected)
    assert len(set(reference_logits(reference,model))) > 1  # Exercise both tree branches.
    if policy == 'ivf_prediction':
        # First-query ranks straddle the rank threshold; shared unseen/count features match.
        assert reference_logits(reference,model)[0] != reference_logits(reference,model)[1]
    metadata = output['policy_metadata_bytes']
    for control,capacity in [('zero',0),('partial',60),('full',sum(index.payload_bytes))]:
        measured = run_tree(tmp_path,ipath,tpath,fp,mp,policy,metadata+capacity,control,total=True)
        assert measured['metadata_accounted'] is True
        assert measured['policy_metadata_bytes'] == metadata
        assert measured['payload_capacity_bytes'] == capacity
        assert_decisions(measured['decisions'],expected_decisions(reference,model,index.payload_bytes,capacity))
        for windows in measured['splits'].values():
            for counters in windows.values():
                assert counters['peak_total_cache_bytes'] == metadata+counters['peak_resident_payload_bytes']
                assert counters['peak_total_cache_bytes'] <= metadata+capacity
                if control == 'zero':
                    assert counters['hits'] == counters['evictions'] == counters['peak_resident_payload_bytes'] == 0
                if control == 'full':
                    assert counters['evictions'] == 0
        if control == 'full':
            for split in ('train','validation'):
                assert measured['splits'][split]['cold']['fetched_bytes'] == sum(index.payload_bytes)
    reset = [d for d in output['decisions'] if d['split']=='validation'][:2]
    for first, later in zip(output['decisions'][:2],reset):
        assert first['probability'] == later['probability']
        assert not later['hit']
    altered = make_trace(tmp_path/'tree_changed_trace',ipath,index,
        queries[:3]+[('train',[2,3])]+queries[5:])
    changed = run_tree(tmp_path,ipath,altered,fp,mp,policy,60,'tree_changed_suffix')
    assert [d for d in changed['decisions'] if d['query_event_id']<=3] == [
        d for d in output['decisions'] if d['query_event_id']<=3]
