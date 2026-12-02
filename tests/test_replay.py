"""Hand-calculated fixed-trace accounting through the real C++ CLI."""
import json
import subprocess
from pathlib import Path
import faiss
import numpy as np
import pytest
from vector_cache_harness.index import IVFIndex
from vector_cache_harness.artifacts import export_index, file_entry, write_manifest

@pytest.mark.parametrize('policy', ['lru', 'tinylfu_lru', 'gds'])
@pytest.mark.parametrize('mode', ['payload', 'total'])
@pytest.mark.parametrize('budget,hits,misses,fetched,evictions', [(60,2,4,108,2),(0,0,6,180,0),(84,3,3,84,0)])
def test_fixed_trace_replay(tmp_path, policy, mode, budget, hits, misses, fetched, evictions):
    x = np.array([-1,1,9,10,11,19,21], dtype=np.float32).reshape(-1,1)
    centers = np.array([0,10,20], dtype=np.float32).reshape(-1,1)
    quantizer = faiss.IndexFlatL2(1)
    quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,1,3)
    native.is_trained = True
    native.add(x)
    index = IVFIndex(x,np.arange(7,dtype=np.uint64),native,centers,
        [np.array([0,1]),np.array([2,3,4]),np.array([5,6])], [24,36,24], {'partitions':3})
    ipath = export_index(index,tmp_path/'artifacts')
    im = json.loads(ipath.read_text())
    trace = tmp_path/'trace'
    trace.mkdir()
    events = trace/'events.csv'
    events.write_text('query_event_id,query_vector_id,split\n1,0,train\n2,1,train\n3,2,train\n4,3,validation\n')
    accesses = trace/'accesses.csv'
    rows = ['query_event_id,partition_id,probe_rank,centroid_distance,payload_bytes,vector_count']
    for event, parts in enumerate([(0,1),(2,1),(0,1),(0,1)],1):
        for rank,p in enumerate(parts,1):
            rows.append(f'{event},{p},{rank},{0 if rank==1 else 100},{index.payload_bytes[p]},{len(index.members[p])}')
    accesses.write_text('\n'.join(rows)+'\n')
    tpath,_ = write_manifest(trace,'h1_workload_trace',{'events':file_entry(events),'accesses':file_entry(accesses)},
        {'nprobes':2,'row_count':8,'metric':'squared_l2','split_events':[3,1]},
        {'index':im['artifact_id'],'prepared':im['parents']['prepared']})
    binary = Path(__file__).resolve().parents[1]/'build'/'harness-runtime'

    def run(name, budget_key, allowance, latency=1):
        config = tmp_path/f'{name}.json'
        settings = {'policy':policy,budget_key:allowance,'warmup_query_events':1,
            'request_latency_ms':latency,'bandwidth_MiB_per_second':100}
        if policy == 'tinylfu_lru':
            settings.update(sketch_width=64, sample_multiplier=100)
        config.write_text(json.dumps(settings))
        output = tmp_path/name
        subprocess.run([str(binary),'replay','--config',str(config),'--index',str(ipath),
            '--trace',str(tpath),'--output',str(output)],check=True,capture_output=True,text=True)
        return json.loads((output/'metrics.json').read_text())

    diagnostic = run('diagnostic', 'payload_budget_bytes', budget)
    metadata = diagnostic['policy_metadata_bytes']
    assert metadata > 0
    result = diagnostic if mode == 'payload' else run('total', 'total_budget_bytes', metadata+budget)
    if mode == 'total' and budget == 60:
        repeat_output = tmp_path/'repeated'
        subprocess.run([str(binary),'replay','--config',str(tmp_path/'total.json'),'--index',str(ipath),
            '--trace',str(tpath),'--output',str(repeat_output)],check=True,capture_output=True,text=True)
        repeated = json.loads((repeat_output/'metrics.json').read_text())
        first = json.loads(json.dumps(result))
        for run_metrics in (first,repeated):
            run_metrics['timing'].pop('empty_bracket_median_cpu_ns')
            run_metrics['timing'].pop('empty_bracket_median_wall_ns')
            for split_metrics in run_metrics['splits'].values():
                for counters in split_metrics.values():
                    counters.pop('cache_decision_wall_ns')
                    counters.pop('cache_decision_cpu_ns')
        assert repeated == first
    assert result['metric_definitions_version'] == 'h1_metrics_v2'
    assert result['dimensions'] == 1
    assert result['cost_model'] == {'request_latency_ms':1,'bandwidth_MiB_per_second':100,
        'request_unit':'one_nonempty_partition_miss','scope':'hypothetical_serial_fetch'}
    assert result['timing']['cpu_clock'] == 'CLOCK_THREAD_CPUTIME_ID'
    assert result['timing']['cpu_timer_includes_wall_clock_reads'] is True
    assert result['timing']['timer_overhead'] == 'raw_uncorrected'
    assert result['timing']['calibration_samples'] == 101
    assert result['timing']['empty_bracket_median_cpu_ns'] >= 0
    assert result['timing']['empty_bracket_median_wall_ns'] >= 0
    if mode == 'total' and budget == 60:
        for latency in (0.1,10):
            scenario = run(f'latency_{latency}', 'total_budget_bytes', metadata+budget, latency)
            assert scenario['cost_model']['request_latency_ms'] == latency
            for windows in scenario['splits'].values():
                for counters in windows.values():
                    assert counters['modeled_fetch_cost_ms'] == pytest.approx(
                        counters['misses']*latency+counters['fetched_bytes']/(100*1024*1024)*1000)
    assert result['metadata_accounted'] is (mode == 'total')
    assert result['payload_capacity_bytes'] == budget
    assert result['policy_metadata_bytes'] == metadata
    assert result['accounting_convention'] == 'allocated_cpp_storage_excludes_allocator_internals'
    if mode == 'total':
        assert result['scope'] == f'total_memory_{policy}_replay'
        assert result['total_budget_bytes'] == metadata+budget
    else:
        assert result['scope'] == 'payload_budget_diagnostic_not_total_memory_comparison'
        assert result['payload_budget_bytes'] == budget
    for split_metrics in result['splits'].values():
        for counters in split_metrics.values():
            assert counters['modeled_distance_evaluations'] == counters['modeled_scanned_vectors']
            assert counters['probe_selection_cpu_ns'] is None
            assert counters['probe_selection_status'] == 'not_executed_frozen_h1_trace'
            assert counters['cache_decision_cpu_ns'] >= 0
            assert counters['cache_decision_wall_ns'] >= 0
            assert counters['peak_policy_metadata_bytes'] == metadata
            assert counters['peak_total_cache_bytes'] == metadata+counters['peak_resident_payload_bytes']
            if mode == 'total':
                assert counters['peak_total_cache_bytes'] <= result['total_budget_bytes']
    # With the identical numeric budget, reserving metadata changes residency.
    if policy == 'lru' and mode == 'total' and budget == 84:
        same_numeric_budget = metadata+24
        payload_run = run('same_payload', 'payload_budget_bytes', same_numeric_budget)
        total_run = run('same_total', 'total_budget_bytes', same_numeric_budget)
        assert payload_run['payload_capacity_bytes'] == same_numeric_budget
        assert total_run['payload_capacity_bytes'] == 24
        assert total_run['splits']['train']['cold']['fetched_bytes'] == 180
        assert payload_run['splits']['train']['cold']['fetched_bytes'] < 180
    if policy == 'tinylfu_lru':
        assert result['sketch_width'] == 64
        assert result['sample_multiplier'] == 100
        assert result['mean_partition_payload_bytes_ceil'] == 28
        assert result['sample_size'] == 100*max(1,budget//28)
        assert result['estimator_version'] == 'cms4_u8_sat15_periodic_halving_v1'
        if budget == 60:
            # C ties A's frequency and is rejected, preserving A for its next hit.
            hits, misses, fetched, evictions = 3, 3, 84, 0
    if policy == 'gds':
        assert result['priority_version'] == 'gds_cost_per_byte_v1'
        assert result['tie_break'] == 'partition_id_ascending'
        if budget == 60:
            # Victims are B, A, B, C; the final B/C tie selects smaller partition ID B.
            hits, misses, fetched, evictions = 0, 6, 180, 4
    cold = result['splits']['train']['cold']
    assert (cold['queries'],cold['accesses'],cold['hits'],cold['misses']) == (3,6,hits,misses)
    assert cold['fetched_bytes'] == fetched
    assert cold['modeled_scanned_vectors'] == 15  # Hits still scan every vector.
    assert cold['evictions'] == evictions
    assert cold['peak_resident_payload_bytes'] <= budget
    assert cold['modeled_fetch_cost_ms'] == pytest.approx(misses+fetched/(100*1024*1024)*1000)
    val = result['splits']['validation']
    assert (val['cold']['hits'],val['cold']['misses'],val['cold']['fetched_bytes']) == (0,2,60)
    assert val['warm']['queries'] == val['warm']['accesses'] == 0
    warm = result['splits']['train']['warm']
    assert (warm['queries'],warm['accesses'],warm['modeled_scanned_vectors']) == (2,4,10)
    if budget == 60:
        expected = {'tinylfu_lru':(3,1,24,0),'lru':(2,2,48,2),'gds':(0,4,120,4)}[policy]
        assert (warm['hits'],warm['misses'],warm['fetched_bytes'],warm['evictions']) == expected


def test_warm_memory_peak_includes_cache_at_warmup_boundary(tmp_path):
    x = np.array([-1,0,1,9,11,20], dtype=np.float32).reshape(-1,1)
    centers = np.array([0,10,20], dtype=np.float32).reshape(-1,1)
    quantizer = faiss.IndexFlatL2(1)
    quantizer.add(centers)
    native = faiss.IndexIVFFlat(quantizer,1,3)
    native.is_trained = True
    native.add(x)
    index = IVFIndex(x,np.arange(6,dtype=np.uint64),native,centers,
        [np.array([0,1,2]),np.array([3,4]),np.array([5])], [36,24,12], {'partitions':3})
    ipath = export_index(index,tmp_path/'artifacts')
    im = json.loads(ipath.read_text())
    trace = tmp_path/'trace'
    trace.mkdir()
    events = trace/'events.csv'
    events.write_text('query_event_id,query_vector_id,split\n1,0,train\n2,1,train\n')
    accesses = trace/'accesses.csv'
    rows = ['query_event_id,partition_id,probe_rank,centroid_distance,payload_bytes,vector_count']
    for event, parts in enumerate([(0,1),(2,1)],1):
        for rank,p in enumerate(parts,1):
            rows.append(f'{event},{p},{rank},{rank-1},{index.payload_bytes[p]},{len(index.members[p])}')
    accesses.write_text('\n'.join(rows)+'\n')
    tpath,_ = write_manifest(trace,'h1_workload_trace',{'events':file_entry(events),'accesses':file_entry(accesses)},
        {'nprobes':2,'row_count':4,'metric':'squared_l2','split_events':[2,0]},
        {'index':im['artifact_id'],'prepared':im['parents']['prepared']})
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'policy':'lru','payload_budget_bytes':60,'warmup_query_events':1,
        'request_latency_ms':1,'bandwidth_MiB_per_second':100}))
    output = tmp_path/'result'
    binary = Path(__file__).resolve().parents[1]/'build'/'harness-runtime'
    subprocess.run([str(binary),'replay','--config',str(config),'--index',str(ipath),
        '--trace',str(tpath),'--output',str(output)],check=True,capture_output=True,text=True)
    result = json.loads((output/'metrics.json').read_text())
    warm = result['splits']['train']['warm']
    # Warmup holds A+B=60. The first warmed access evicts A, leaving C+B=36.
    # Measurement must include the 60 bytes present before that eviction.
    assert (warm['queries'],warm['fetched_bytes'],warm['evictions']) == (1,12,1)
    assert warm['peak_resident_payload_bytes'] == 60
    assert warm['peak_total_cache_bytes'] == result['policy_metadata_bytes']+60
