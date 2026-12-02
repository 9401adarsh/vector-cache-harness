import numpy as np
import pytest
from vector_cache_harness.train_reuse import prediction_metrics, fit_select


def test_ap_groups_ties_and_calibration_boundaries():
    a=prediction_metrics(np.array([1,1,0]),np.array([.9,.6,.6]))
    b=prediction_metrics(np.array([1,0,1]),np.array([.9,.6,.6]))
    assert a['average_precision']==pytest.approx(5/6)
    assert a['average_precision']==b['average_precision']
    assert len(a['precision_recall'])==2
    assert a['precision_recall'][1]['selected_examples']==3
    z=prediction_metrics(np.array([0,1,1]),np.array([0,.1,1.]))
    assert [x['count'] for x in z['calibration']]==[1,1,0,0,0,0,0,0,0,1]
    assert prediction_metrics(np.array([0,0]),np.array([.1,.2]))['average_precision'] is None


def test_scaler_and_constant_reference_only_use_training():
    x=np.array([[0.,1.],[1.,2.],[2.,3.],[3.,4.]])
    y=np.array([0,0,1,1])
    result=fit_select(x,y,np.array([[100.,200.],[200.,300.]]),np.array([1,1]),[.01,.1,1])
    np.testing.assert_allclose(result['scaler'].mean_,x.mean(axis=0))
    assert result['selected_C']==.01  # All-positive validation AP ties select smaller C.
