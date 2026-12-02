"""Cross-language inference, extreme logits, and unchanged-prefix correctness."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest
from scipy.special import expit

NAMES = ['unseen','log_recency','log_prior_count','log_count_short','log_count_medium','log_count_long','log_payload_bytes','log_canonical_fetch_ms','probe_rank','mean_previous_rank','relative_centroid_distance','mean_previous_distance','coaccess_mean','coaccess_max','spatial_activity']
META = ['query_event_id','partition_id','split','split_query_index']

@pytest.mark.parametrize('count', [8,12,15])
def test_runtime_float64_and_prefix(tmp_path, count):
    x=np.arange(90,dtype=np.float64).reshape(6,15)/17
    x[2,0],x[3,0]=10000,-10000
    means=np.linspace(-0.7,0.9,count)
    scales=np.linspace(0.5,2.5,count)
    weights=np.linspace(0.8,-0.3,count)
    model=dict(schema_version=1,feature_schema='h1_features_v1',feature_names=NAMES[:count],
        transforms=['already_applied']*count,means=means.tolist(),scales=scales.tolist(),weights=weights.tolist(),intercept=-0.4,
        training_provenance=dict(index_id='fixture-index',feature_config_sha256='fixture-config',trace_id='training-trace'))
    model_path=tmp_path/'model.json';model_path.write_text(json.dumps(model))
    binary=Path(__file__).resolve().parents[1]/'build/harness-score'
    def score(name,values):
        directory=tmp_path/name;directory.mkdir()
        features=directory/'features.csv'
        with features.open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(META+NAMES)
            for i,row in enumerate(values): writer.writerow([100+i,i%3,'validation',i+1,*row])
        (directory/'features.json').write_text(json.dumps(dict(status='complete',feature_schema='h1_features_v1',
            feature_names=NAMES,config_sha256='fixture-config',index_id='fixture-index',trace_id=name,rows=len(values))))
        output=directory/'scored'
        subprocess.run([str(binary),'--model',str(model_path),'--features',str(features),'--output',str(output)],check=True,capture_output=True,text=True)
        with (output/'predictions.csv').open() as f: predictions=list(csv.DictReader(f))
        result=json.loads((output/'scores.json').read_text())
        assert result['status']=='complete' and result['rows']==len(values)
        assert result['index_id']=='fixture-index' and result['trace_id']==name
        assert result['model_sha256']==hashlib.sha256(model_path.read_bytes()).hexdigest()
        assert result['features_sha256']==hashlib.sha256(features.read_bytes()).hexdigest()
        assert result['inference_cpu_ns']>=0
        assert [p['query_event_id'] for p in predictions]==[str(100+i) for i in range(len(values))]
        assert [p['partition_id'] for p in predictions]==[str(i%3) for i in range(len(values))]
        assert all(p['split']=='validation' for p in predictions)
        assert [p['split_query_index'] for p in predictions]==[str(i+1) for i in range(len(values))]
        return np.array([float(p['probability']) for p in predictions])
    original=score('original-trace',x)
    expected=expit(-0.4+((x[:,:count]-means)/scales)@weights)
    np.testing.assert_allclose(original,expected,rtol=0,atol=1e-9)
    assert original[2]==1 and original[3]==0
    changed=x.copy();changed[4:]*=-100
    modified=score('changed-suffix-trace',changed)
    np.testing.assert_array_equal(original[:4],modified[:4])
