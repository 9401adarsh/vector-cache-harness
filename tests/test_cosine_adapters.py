"""Cosine scientific slice: normalization, identity, membership and exact ties."""
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from vector_cache_harness.metrics import normalize_rows,distances,centroid_distances
from vector_cache_harness.data import prepare_glove
from vector_cache_harness.artifacts import load_manifest,load_array,export_index
from vector_cache_harness.index import build_index
from vector_cache_harness.reference import exact_reference


def brute(database,ids,q,k):
    scores=[]
    for x in database:
        dot=0.
        for a,b in zip(x,q):dot+=float(a)*float(b)
        scores.append(max(0.,min(2.,1-dot)))
    order=sorted(range(len(ids)),key=lambda i:(scores[i],int(ids[i])))[:k]
    return np.asarray(ids)[order],np.asarray(scores)[order]


def test_preparation_normalizes_and_records_original_zero_ids(tmp_path):
    source=tmp_path/'glove-100-angular.hdf5'
    with h5py.File(source,'w') as f:
        f.attrs['distance']='angular'
        f['train']=np.array([[3,4],[0,0],[-3,4]],np.float32)
        f['test']=np.array([[0,0],[4,3]],np.float32)
    path=prepare_glove(source,tmp_path/'prepared',verify_benchmark_shape=False)
    m=load_manifest(path)
    np.testing.assert_array_equal(load_array(path,m,'database_ids'),[0,2])
    np.testing.assert_array_equal(load_array(path,m,'query_ids'),[1])
    np.testing.assert_allclose(np.linalg.norm(load_array(path,m,'database'),axis=1),1,atol=1e-7)
    excluded=json.loads((path.parent/m['files']['exclusions']['path']).read_text())
    assert excluded['database']['zero_norm_original_ids']==[1]
    assert excluded['queries']['zero_norm_original_ids']==[0]
    with h5py.File(source,'a') as f:f['train'][0,0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):
        prepare_glove(source,tmp_path/'rejected',verify_benchmark_shape=False)


def test_cosine_index_and_reference_preserve_exact_ids_and_ties(tmp_path):
    rng=np.random.default_rng(1)
    x,_,_=normalize_rows(rng.normal(size=(150,7)))
    x[2]=x[1];ids=np.arange(len(x),dtype=np.uint64)[::-1].copy()
    queries=np.stack([x[1],x[3],-x[0]])
    index=build_index(x,ids,partitions=4,seed=0,metric='cosine')
    np.testing.assert_allclose(np.linalg.norm(index.centroids,axis=1),1,atol=1e-7)
    np.testing.assert_array_equal(np.sort(np.concatenate(index.members)),np.arange(len(x)))
    path=export_index(index,tmp_path/'bundle');m=load_manifest(path)
    assert m['settings']['metric']=='cosine'
    answers,scores=exact_reference(x,ids,queries,k=10,metric='cosine',chunk_rows=31,batch_size=2)
    for i,q in enumerate(queries):
        expected,expected_scores=brute(x,ids,q,10)
        np.testing.assert_array_equal(answers[i],expected)
        np.testing.assert_array_equal(scores[i],expected_scores)
        np.testing.assert_array_equal(index.search(q,4,10)[0],expected)
    masked=centroid_distances(np.array([[1,0],[0,0],[0,1]],np.float32),np.array([1,0],np.float32),'cosine',[1,0,0])
    assert masked[0]==0 and np.isinf(masked[1:]).all()


def test_reference_boundary_ties_and_normalization_rounding():
    x=np.array([[1,0],[1,0],[0,1],[0,-1],[-1,0]],np.float32)
    ids=np.array([9,3,8,2,1],np.uint64)
    q=np.array([[1,0]],np.float32)
    answers,scores=exact_reference(x,ids,q,k=3,metric='cosine',chunk_rows=2,batch_size=1)
    np.testing.assert_array_equal(answers[0],[3,9,2])
    np.testing.assert_array_equal(scores[0],[0,0,1])
