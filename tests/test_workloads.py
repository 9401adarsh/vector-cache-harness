import numpy as np
from vector_cache_harness import workloads as w


def fixture():
    q=np.column_stack((np.arange(80,dtype=np.float32),np.zeros(80,dtype=np.float32)))
    ids=np.arange(1000,1080,dtype=np.uint64)
    regions=np.arange(80)%4
    return q,ids,regions


def test_streams_are_deterministic_unique_and_stay_in_split_pool():
    q,ids,regions=fixture()
    for family in w.FAMILIES:
        a=w.generate(family,q,ids,regions,20,seed=7,hotsets=[[0,1],[2,3]],shift_interval=10,nearby_candidates=3)
        b=w.generate(family,q,ids,regions,20,seed=7,hotsets=[[0,1],[2,3]],shift_interval=10,nearby_candidates=3)
        np.testing.assert_array_equal(a,b)
        assert len(set(a.tolist()))==20
        assert set(a.tolist()) <= set(ids.tolist())


def test_hotspot_share_and_shift_are_realized():
    q,ids,regions=fixture()
    stationary=w.generate("stationary_hotspots",q,ids,regions,20,seed=7,hotsets=[[0,1],[2,3]],shift_interval=10)
    assert sum(regions[int(i)-1000] in [0,1] for i in stationary)==16
    shifting=w.generate("shifting_hotspots",q,ids,regions,20,seed=7,hotsets=[[0,1],[2,3]],shift_interval=10)
    for phase,hot in enumerate([[0,1],[2,3]]):
        assert sum(regions[int(i)-1000] in hot for i in shifting[phase*10:(phase+1)*10])==8


def test_nearby_steps_are_among_nearest_unused_queries():
    q,ids,regions=fixture()
    result=w.generate("nearby_distinct",q,ids,regions,20,seed=7,nearby_candidates=3)
    used={int(result[0])}
    for previous,current in zip(result,result[1:]):
        eligible=[int(i) for i in ids if int(i) not in used]
        nearest=sorted(eligible,key=lambda i: ((i-int(previous))**2,i))[:3]
        assert int(current) in nearest
        used.add(int(current))


def test_repeated_hotspots_preserve_share_phase_and_split_pool():
    q,ids,regions=fixture()
    for family in ('stationary_hotspots','shifting_hotspots'):
        args=dict(seed=7,hotsets=[[0,1],[2,3]],shift_interval=100,allow_repeats=True)
        a=w.generate(family,q,ids,regions,200,**args)
        np.testing.assert_array_equal(a,w.generate(family,q,ids,regions,200,**args))
        assert len(a)==200 and len(set(a.tolist()))<200
        assert set(a.tolist()) <= set(ids.tolist())
        for phase in range(2):
            hot=[0,1] if family=='stationary_hotspots' or phase==0 else [2,3]
            if family=='stationary_hotspots':
                assert sum(regions[int(i)-1000] in hot for i in a)==160
            else:
                assert sum(regions[int(i)-1000] in hot for i in a[phase*100:(phase+1)*100])==80
