"""Declared profile distances over stored float32 vectors; no implicit renormalization."""
import numpy as np

METRICS=('squared_l2','cosine')


def normalize_rows(values):
    """Return float32 unit rows, retained original positions, and zero positions."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite vector matrix')
    norms=np.sqrt(np.sum(x*x,axis=1,dtype=np.float64))
    valid=norms>0
    return np.asarray(x[valid]/norms[valid,None],dtype=np.float32),np.flatnonzero(valid),np.flatnonzero(~valid)


def require_unit_rows(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Expected finite unit-vector matrix')
    norms=np.sqrt(np.sum(x*x,axis=1,dtype=np.float64))
    if np.any(np.abs(norms-1)>1e-5):raise ValueError('Cosine profile requires prepared nonzero unit vectors')


def distances(matrix,query,metric='squared_l2'):
    x=np.asarray(matrix,dtype=np.float32);q=np.asarray(query,dtype=np.float32)
    if metric not in METRICS:raise ValueError('Unsupported distance metric')
    if x.ndim!=2 or q.shape!=(x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError('Distance inputs must be finite and dimension-compatible')
    if metric=='squared_l2':return np.sum((x-q)**2,axis=1,dtype=np.float32)
    if not np.any(q):raise ValueError('Zero query is excluded from cosine profile')
    dot=np.zeros(len(x),dtype=np.float64)
    for coordinate in range(x.shape[1]):
        dot+=x[:,coordinate].astype(np.float64)*float(q[coordinate])
    return np.clip(1-dot,0,2)


def centroid_distances(centers,query,metric='squared_l2',counts=None):
    scores=distances(centers,query,metric)
    if metric=='cosine':
        excluded=~np.any(np.asarray(centers)!=0,axis=1)
        if counts is not None:excluded|=np.asarray(counts)==0
        scores[excluded]=np.inf
    return scores
