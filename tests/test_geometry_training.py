"""Twelve-feature training artifacts replay through the real online cache."""
import json
import sys
import numpy as np

from vector_cache_harness import train_reuse
from vector_cache_harness.feature_reference import FEATURE_NAMES, export_reference
from test_features import CONFIG, make_index, make_trace
from test_learned_replay import replay, oracle, assert_decisions


def test_geometry_training_exports_twelve_features_and_replays(tmp_path, monkeypatch):
    ipath,index=make_index(tmp_path/'artifacts',nonempty=4)
    patterns=[[0,1],[0,2],[1,3],[0,2],[2,3],[2,3],[0,1],[1,2]]
    queries=[(split,p) for split in ('train','validation') for p in patterns]
    workloads=tmp_path/'workloads';workloads.mkdir()
    trace=make_trace(workloads/'random_distinct',ipath,index,queries)
    fp=tmp_path/'features.json';fp.write_text(json.dumps(CONFIG))
    config=tmp_path/'training.json';config.write_text(json.dumps(dict(
        horizon_queries=1,C_grid=[.1],max_iter=1000,tol=1e-6,seed=0,
        bootstrap_repetitions=4,bootstrap_block_queries=2,extended_feature_count=12)))
    out=tmp_path/'models'
    monkeypatch.setattr(train_reuse,'FAMILIES',['random_distinct'])
    monkeypatch.setattr(sys,'argv',['train_reuse','--index',str(ipath),'--workloads',str(workloads),
        '--feature-config',str(fp),'--config',str(config),'--output',str(out)])
    train_reuse.main()
    mp=out/'random_distinct/history_ivf-model.json';model=json.loads(mp.read_text())
    assert model['feature_names']==FEATURE_NAMES[:12]
    assert len(model['weights'])==12
    assert model['training_provenance']['fit_split']=='train'
    assert model['training_provenance']['final_test_used'] is False
    ref=export_reference(ipath,trace,CONFIG)
    training=np.asarray([r['features'][:12] for r in ref['rows'] if r['split']=='train'])[:-2]
    np.testing.assert_allclose(model['means'],training.mean(axis=0),atol=1e-12)
    result=replay(tmp_path,ipath,trace,fp,mp,'ivf_prediction',24,'trained-replay')
    assert_decisions(result['decisions'],oracle(ref,model,index.payload_bytes,24))
