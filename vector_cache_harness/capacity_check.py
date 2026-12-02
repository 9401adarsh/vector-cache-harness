"""Sequential validation-only capacity controls; no tuning or final-test comparisons."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from .artifacts import digest, load_array, load_manifest
from .workloads import FAMILIES

POLICY_CONFIGS = {'lru': 'lru-total-memory.json',
                  'tinylfu_lru': 'tinylfu-total-memory.json', 'gds': 'gds-total-memory.json'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def index_payload(index_path):
    index = load_manifest(index_path)
    prepared_path = index_path.parent/index['settings']['prepared_manifest']
    prepared = load_manifest(prepared_path)
    require(index['kind'] == 'index' and prepared['kind'] == 'prepared', 'Wrong artifact kinds')
    require(index['parents']['prepared'] == prepared['artifact_id'], 'Prepared identity mismatch')
    rows, dimensions = prepared['files']['database']['shape']
    require(dimensions > 0, 'Invalid database dimensions')
    offsets = [int(x) for x in load_array(index_path,index,'offsets')]
    partitions = index['settings']['partitions']
    require(len(offsets) == partitions+1 and offsets[0] == 0 and offsets[-1] == rows,
            'Invalid offset coverage')
    require(all(a <= b for a,b in zip(offsets,offsets[1:])), 'Unsorted offsets')
    counts = [b-a for a,b in zip(offsets,offsets[1:])]
    payloads = [count*(4*dimensions+8) for count in counts]
    return index, prepared, counts, payloads


def trace_expectations(path, trace, counts, payloads, warmup):
    """Independent zero/full oracles; seen sets include the current split's warmup."""
    def counters():
        return dict(queries=0, accesses=0, nonempty=0, modeled_scanned_vectors=0,
                    zero_misses=0, zero_fetched_bytes=0, full_misses=0, full_fetched_bytes=0)
    expected = {}
    previous_split = None
    previous_event = None
    seen = set()
    rows = 0
    files = trace['files']
    with (path.parent/files['events']['path']).open(newline='') as ef, \
         (path.parent/files['accesses']['path']).open(newline='') as af:
        accesses = iter(csv.DictReader(af))
        for event in csv.DictReader(ef):
            event_id = int(event['query_event_id'])
            split = event['split']
            require(split in ('train','validation'), 'Capacity checks exclude final test')
            require(previous_event is None or event_id > previous_event, 'Unordered events')
            previous_event = event_id
            if split != previous_split:
                require(split not in expected, 'Trace returns to an earlier split')
                expected[split] = {'cold':counters(), 'warm':counters()}
                previous_split = split
                position = 0
                seen = set()
            position += 1
            windows = [expected[split]['cold']]
            if position > warmup:
                windows.append(expected[split]['warm'])
            for window in windows:
                window['queries'] += 1
            query_partitions = set()
            for rank in range(1,trace['settings']['nprobes']+1):
                access = next(accesses, None)
                require(access is not None, 'Missing accesses')
                partition = int(access['partition_id'])
                require(int(access['query_event_id']) == event_id and int(access['probe_rank']) == rank,
                        'Access event/rank mismatch')
                require(0 <= partition < len(payloads) and partition not in query_partitions,
                        'Invalid/duplicate probe')
                query_partitions.add(partition)
                size, count = payloads[partition], counts[partition]
                require(int(access['payload_bytes']) == size and int(access['vector_count']) == count,
                        'Trace payload/count mismatch')
                compulsory = bool(size) and partition not in seen
                for window in windows:
                    window['accesses'] += 1
                    window['modeled_scanned_vectors'] += count
                    window['nonempty'] += bool(size)
                    window['zero_misses'] += bool(size)
                    window['zero_fetched_bytes'] += size
                    window['full_misses'] += compulsory
                    window['full_fetched_bytes'] += size if compulsory else 0
                if size:
                    seen.add(partition)
                rows += 1
        require(next(accesses,None) is None, 'Extra accesses')
    require(rows == trace['settings']['row_count'], 'Trace row count mismatch')
    require(set(expected) == {'train','validation'}, 'Both pilot splits are required')
    if 'split_events' in trace['settings']:
        require([expected[s]['cold']['queries'] for s in ('train','validation')] ==
                trace['settings']['split_events'], 'Split event count mismatch')
    return expected


def check_metrics(metrics, expected, config, capacity, index_id, trace_id, config_sha256):
    require(metrics['status'] == 'complete' and metrics['metadata_accounted'] is True,
            'Replay did not complete with metadata accounting')
    require(metrics['policy'] == config['policy'] and metrics['scope'] ==
            'total_memory_'+config['policy']+'_replay', 'Wrong policy/scope')
    require(metrics['index_id'] == index_id and metrics['trace_id'] == trace_id and
            metrics['config_sha256'] == config_sha256, 'Replay input identity mismatch')
    budget, metadata = config['total_budget_bytes'], metrics['policy_metadata_bytes']
    require(metrics['total_budget_bytes'] == budget and metrics['payload_capacity_bytes'] == budget-metadata,
            'Budget/metadata mismatch')
    require(metrics['warmup_query_events'] == config['warmup_query_events'], 'Wrong warmup')
    require(metrics['accounting_convention'] == 'allocated_cpp_storage_excludes_allocator_internals',
            'Unknown accounting convention')
    require(set(metrics['splits']) == set(expected), 'Replay split mismatch')
    pressure = False
    for split, windows in expected.items():
        for window, oracle in windows.items():
            actual = metrics['splits'][split][window]
            prefix = f'{config["policy"]}/{capacity}/{split}/{window}: '
            for key in ('queries','accesses','modeled_scanned_vectors'):
                require(actual[key] == oracle[key], prefix+key+' mismatch')
            require(actual['hits']+actual['misses'] == oracle['nonempty'], prefix+'nonempty count mismatch')
            require(actual['peak_policy_metadata_bytes'] == metadata, prefix+'metadata peak mismatch')
            require(actual['peak_total_cache_bytes'] == metadata+actual['peak_resident_payload_bytes'] <= budget,
                    prefix+'memory bound/accounting mismatch')
            modeled = (config['request_latency_ms']*actual['misses'] +
                       actual['fetched_bytes']/config['bandwidth_MiB_per_second']/1048576*1000)
            require(math.isclose(actual['modeled_fetch_cost_ms'],modeled,rel_tol=1e-9,abs_tol=1e-7),
                    prefix+'fetch cost mismatch')
            require(oracle['full_fetched_bytes'] <= actual['fetched_bytes'] <= oracle['zero_fetched_bytes'],
                    prefix+'fetched bytes outside zero/full bounds')
            require(oracle['full_misses'] <= actual['misses'] <= oracle['zero_misses'],
                    prefix+'misses outside zero/full bounds')
            require(all(v >= 0 for v in actual.values() if isinstance(v,(int,float))), prefix+'negative counter')
            if metrics.get('metric_definitions_version') == 'h1_metrics_v2':
                require(actual['modeled_distance_evaluations'] == oracle['modeled_scanned_vectors'], prefix+'distance count mismatch')
                require(actual['probe_selection_cpu_ns'] is None and actual['probe_selection_status'] == 'not_executed_frozen_h1_trace', prefix+'unexpected probe measurement')
            if capacity in ('zero','full'):
                require(actual['misses'] == oracle[capacity+'_misses'] and
                        actual['fetched_bytes'] == oracle[capacity+'_fetched_bytes'],
                        prefix+'control oracle mismatch')
                require(actual['evictions'] == 0, prefix+'control evicted')
            if capacity == 'zero':
                require(actual['hits'] == actual['peak_resident_payload_bytes'] == 0, prefix+'zero cache retained payload')
            if capacity.endswith('pct'):
                pressure |= actual['evictions'] > 0 or actual['misses'] > oracle['full_misses']
    return pressure


def provenance(root, binary, configs):
    paths = set(root.joinpath('sim').rglob('*.cpp')) | set(root.joinpath('sim').rglob('*.hpp'))
    paths |= set(root.joinpath('vector_cache_harness').glob('*.py'))
    paths |= {root/'sim/CMakeLists.txt', *configs.values()}
    paths |= {p for p in (root/'requirements-lock.txt',root/'pyproject.toml') if p.exists()}
    cmake_cache = binary.parent/'CMakeCache.txt'
    require(cmake_cache.is_file(), 'Build provenance requires CMakeCache.txt beside binary')
    paths.add(cmake_cache)
    paths |= set(binary.parent.glob('CMakeFiles/*/CMakeCXXCompiler.cmake'))
    paths |= set(binary.parent.glob('CMakeFiles/*/flags.make'))
    paths |= set(binary.parent.glob('CMakeFiles/*/link.txt'))
    hashes = {str(p.resolve()):digest(p) for p in sorted(paths)}
    build = {}
    for line in cmake_cache.read_text().splitlines():
        if not line.startswith(('#','//')) and '=' in line and ':' in line.split('=',1)[0]:
            key, value = line.split('=',1)
            if key.startswith(('CMAKE_BUILD_TYPE:','CMAKE_CXX_COMPILER:','CMAKE_CXX_FLAGS','CMAKE_GENERATOR:')):
                build[key] = value
    return dict(binary=str(binary), binary_sha256=digest(binary), source_build_config_sha256=hashes,
                cmake_cache=str(cmake_cache), build_settings=build, platform=platform.platform(),
                machine=platform.machine(), python=sys.version, executable=sys.executable,
                environment={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS') if k in os.environ},
                command=sys.argv, active_effort='unmeasured')


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--workloads',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--binary',type=Path,default=root/'build/harness-runtime')
    parser.add_argument('--configs',type=Path,default=root/'configs')
    args = parser.parse_args()
    args.index, args.workloads, args.output, args.binary = (p.resolve() for p in
        (args.index,args.workloads,args.output,args.binary))
    require(not args.output.exists(), 'Output must be a new directory')
    started = time.perf_counter()
    index, prepared, counts, payloads = index_payload(args.index)
    total_payload = sum(payloads)
    require(total_payload > 0, 'Capacity-pressure check requires a nonempty index')
    config_paths = {policy:(args.configs/name).resolve() for policy,name in POLICY_CONFIGS.items()}
    configs = {policy:json.loads(path.read_text()) for policy,path in config_paths.items()}
    for policy, config in configs.items():
        require(config['policy'] == policy and config['warmup_query_events'] == 100, 'Expected policy and 100-event warmup')
    traces, expectations = {}, {}
    for family in FAMILIES:
        path = args.workloads/family/'manifest.json'
        trace = load_manifest(path)
        require(trace['kind'] == 'h1_workload_trace' and trace['parents']['index'] == index['artifact_id'] and
                trace['parents']['prepared'] == prepared['artifact_id'], 'Trace parent identity mismatch')
        traces[family] = (path,trace)
        expectations[family] = trace_expectations(path,trace,counts,payloads,100)
    saved_provenance = provenance(root,args.binary,config_paths)
    saved_provenance['started_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True,exist_ok=False)
    save_json(args.output/'provenance.json',saved_provenance)
    save_json(args.output/'expected-controls.json',expectations)
    records, rows = [], []
    pressure = {policy:False for policy in POLICY_CONFIGS}
    for family,(trace_path,trace) in traces.items():
        for policy, template in configs.items():
            metadata = None
            for capacity, percent in (('1pct',1),('5pct',5),('20pct',20),('zero',0),('full',100)):
                budget = total_payload*percent//100 if capacity.endswith('pct') else metadata+(total_payload if capacity == 'full' else 0)
                config = dict(template)
                config.pop('payload_budget_bytes',None)
                config['total_budget_bytes'] = budget
                config_path = args.output/'configs'/family/policy/(capacity+'.json')
                config_path.parent.mkdir(parents=True,exist_ok=True)
                save_json(config_path,config)
                run_output = args.output/'runs'/family/policy/capacity
                command = [str(args.binary),'replay','--config',str(config_path),'--index',str(args.index),
                           '--trace',str(trace_path),'--output',str(run_output)]
                run_started = time.perf_counter()
                run = subprocess.run(command,capture_output=True,text=True)
                elapsed = time.perf_counter()-run_started
                log = config_path.with_suffix('.log')
                log.write_text(run.stdout+run.stderr)
                require(run.returncode == 0, f'Replay failed ({run.returncode}); see {log}')
                metrics_path = run_output/'metrics.json'
                metrics = json.loads(metrics_path.read_text())
                config_hash = digest(config_path)
                pressure[policy] |= check_metrics(metrics,expectations[family],config,capacity,
                                                  index['artifact_id'],trace['artifact_id'],config_hash)
                require(digest(run_output/'config.json') == config_hash, 'Runtime config copy mismatch')
                if metadata is None:
                    metadata = metrics['policy_metadata_bytes']
                require(metrics['policy_metadata_bytes'] == metadata, 'Policy metadata changed across capacities')
                record = dict(family=family,policy=policy,capacity=capacity,total_budget_bytes=budget,
                              payload_capacity_bytes=metrics['payload_capacity_bytes'],policy_metadata_bytes=metadata,
                              metrics_path=str(metrics_path.relative_to(args.output)),config_path=str(config_path.relative_to(args.output)),
                              index_id=index['artifact_id'],trace_id=trace['artifact_id'],config_sha256=config_hash,
                              elapsed_seconds=elapsed,checks='passed')
                records.append(record)
                for split, windows in metrics['splits'].items():
                    for window, counters in windows.items():
                        rows.append(record | dict(split=split,window=window) | counters)
                print(f'{len(records)}/60 {family}/{policy}/{capacity}: checked ({elapsed:.3f}s)',flush=True)
    require(len(records) == 60 and all(pressure.values()), 'Matrix incomplete or no fractional cache pressure')
    require(digest(args.binary) == saved_provenance['binary_sha256'], 'Binary changed during matrix')
    for path, expected_hash in saved_provenance['source_build_config_sha256'].items():
        require(digest(path) == expected_hash, f'Input source/build/config changed: {path}')
    with (args.output/'metrics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output/'summary.json',dict(status='complete',scope='validation_capacity_correctness_controls',
        run_count=len(records),index_id=index['artifact_id'],index_payload_bytes=total_payload,
        warmup_query_events=100,elapsed_seconds=time.perf_counter()-started,
        active_effort='unmeasured',fractional_pressure_by_policy=pressure,
        tinylfu_configuration='fixed supplied configuration; not validation-tuned',
        memory_accounting='allocated_cpp_storage_excludes_allocator_internals',
        provenance_path='provenance.json',oracle_path='expected-controls.json',metrics_csv='metrics.csv',
        runs=records,warm_validation=[r for r in rows if r['split']=='validation' and r['window']=='warm']))


if __name__ == '__main__':
    main()
