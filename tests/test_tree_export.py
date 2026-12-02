"""Frozen numeric tree export must preserve predictions and split boundaries."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def test_frozen_tree_values_and_threshold_routes_match_sklearn():
    from vector_cache_harness.export_trees import export_model, predict_exported, verify_export
    from vector_cache_harness.feature_reference import FEATURE_NAMES
    rng = np.random.default_rng(19)
    X = rng.normal(size=(160,8))
    y = ((X[:,0] > .17) ^ (X[:,1] > -.3)).astype(int)
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(max_iter=7,max_depth=3,min_samples_leaf=5,
            learning_rate=.17,early_stopping=False,random_state=0).fit(X,y)
        artifact = export_model(model,FEATURE_NAMES[:8],{'index_id':'index'})
        expected = model.predict_proba(X)[:,1]
        np.testing.assert_allclose(predict_exported(artifact,X),expected,rtol=0,atol=1e-12)
        verified = verify_export(model,artifact,X)
    assert verified['rows'] == 160
    internal = sum(not node['is_leaf'] for tree in artifact['trees'] for node in tree['nodes'])
    assert verified['threshold_probes'] == 2*internal and internal > 0
    assert verified['source_max_abs_error'] < 1e-12
    assert verified['threshold_max_abs_error'] < 1e-12
    # sklearn predictor leaves already contain learning-rate shrinkage.
    for tree,predictors in zip(artifact['trees'],model._predictors):
        for node,original in zip(tree['nodes'],predictors[0].nodes):
            if node['is_leaf']:
                assert node['value'] == float(original['value'])


def test_export_keeps_binary_baseline_when_every_tree_is_a_leaf():
    from vector_cache_harness.export_trees import export_model,predict_exported,verify_export
    from vector_cache_harness.feature_reference import FEATURE_NAMES
    X=np.zeros((40,15)); y=np.array([0]*10+[1]*30)
    with threadpool_limits(limits=1):
        model=HistGradientBoostingClassifier(max_iter=3,min_samples_leaf=30,early_stopping=False).fit(X,y)
        artifact=export_model(model,FEATURE_NAMES,{'index_id':'index'})
        np.testing.assert_allclose(predict_exported(artifact,X),model.predict_proba(X)[:,1],rtol=0,atol=1e-12)
        verified=verify_export(model,artifact,X)
    assert verified['threshold_probes']==0
    np.testing.assert_allclose(predict_exported(artifact,X),.75,rtol=0,atol=1e-12)
