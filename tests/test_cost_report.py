import pytest
from vector_cache_harness.cost_report import cost_components

@pytest.mark.parametrize('latency,fetch,total', [(0.1,10.2,13.2),(1,12,15),(10,30,33)])
def test_cost_components_keep_cpu_wall_and_models_separate(latency,fetch,total):
    counters = dict(misses=2, fetched_bytes=1048576, modeled_distance_evaluations=1000,
                    cache_decision_cpu_ns=2000000, cache_decision_wall_ns=3000000,
                    probe_selection_cpu_ns=None)
    result = cost_components(counters,latency,100,1000)
    assert result['modeled_fetch_ms'] == pytest.approx(fetch)
    assert result['estimated_scan_cpu_ms'] == 1
    assert result['measured_policy_cpu_ms'] == 2
    assert result['measured_policy_wall_ms'] == 3
    assert result['estimated_serial_fetch_scan_policy_ms'] == pytest.approx(total)
    assert result['probe_selection_cpu_ms'] is None


def test_hits_remove_fetch_but_not_scan_cost():
    counters = dict(misses=0,fetched_bytes=0,modeled_distance_evaluations=1000,
                    cache_decision_cpu_ns=0,cache_decision_wall_ns=0,probe_selection_cpu_ns=None)
    result=cost_components(counters,10,100,1000)
    assert result['modeled_fetch_ms']==0
    assert result['estimated_scan_cpu_ms']==1
    assert result['estimated_serial_fetch_scan_policy_ms']==1
