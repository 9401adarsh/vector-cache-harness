"""Replay hypothetical storage scenarios; report measured and modeled components separately."""
import argparse
import csv
import json
import math
import platform
from pathlib import Path
import subprocess
import time

from .artifacts import digest, load_manifest
from .capacity_check import (POLICY_CONFIGS, FAMILIES, index_payload, trace_expectations,
                             check_metrics, provenance, require, save_json)

METRICS = {
    'fetched_bytes': {'kind':'counted_from_trace_and_cache_decisions','unit':'bytes'},
    'modeled_distance_evaluations': {'kind':'counted_full_scan_work_not_executed_in_replay','unit':'query_vector_distances'},
    'modeled_fetch_ms': {'kind':'hypothetical_storage_model','unit':'ms'},
    'estimated_scan_cpu_ms': {'kind':'extrapolated_from_resident_kernel_measurement','unit':'ms'},
    'measured_policy_cpu_ms': {'kind':'measured_thread_cpu_raw_timer_inclusive','unit':'ms'},
    'measured_policy_wall_ms': {'kind':'measured_elapsed_wall','unit':'ms'},
    'probe_selection_cpu_ms': {'kind':'unavailable_in_frozen_H1_replay','unit':'ms'},
    'estimated_serial_fetch_scan_policy_ms': {'kind':'partial_serial_model_not_end_to_end_latency','unit':'ms'},
}


def cost_components(counters, latency_ms, bandwidth_MiB_per_second, scan_cpu_ns_per_vector):
    require(math.isfinite(latency_ms) and latency_ms >= 0 and
            math.isfinite(bandwidth_MiB_per_second) and bandwidth_MiB_per_second > 0 and
            math.isfinite(scan_cpu_ns_per_vector) and scan_cpu_ns_per_vector >= 0, 'Invalid cost coefficients')
    fetch = counters['misses']*latency_ms+counters['fetched_bytes']/1048576/bandwidth_MiB_per_second*1000
    scan = counters['modeled_distance_evaluations']*scan_cpu_ns_per_vector/1e6
    cpu = counters['cache_decision_cpu_ns']/1e6
    probe = counters['probe_selection_cpu_ns']
    return dict(modeled_fetch_ms=fetch,estimated_scan_cpu_ms=scan,measured_policy_cpu_ms=cpu,
                measured_policy_wall_ms=counters['cache_decision_wall_ns']/1e6,
                probe_selection_cpu_ms=None if probe is None else probe/1e6,
                estimated_serial_fetch_scan_policy_ms=fetch+scan+cpu)


def cpu_model():
    if platform.system()=='Darwin':
        return subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    path=Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if ':' in line:
                key,value=line.split(':',1)
                if key.strip() in ('model name','Hardware','Processor'):
                    return value.strip()
    return 'unavailable'


def verify_scan_producer(scan,binary):
    producer=scan['producer']
    require(producer['binary_sha256']==digest(binary),'Scan calibration was produced by another binary; rerun benchmark')
    require(producer['cmake_cache_sha256']==digest(binary.parent/'CMakeCache.txt'),'Scan calibration build configuration differs')
    require(producer['system']==platform.system() and producer['release']==platform.release() and
            producer['machine']==platform.machine() and producer['cpu_model']==cpu_model() and
            producer['cpu_model']!='unavailable','Scan calibration machine differs; rerun benchmark')
    return producer


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('index','workloads','scan-benchmark','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--binary',type=Path,default=root/'build/harness-runtime')
    parser.add_argument('--configs',type=Path,default=root/'configs')
    parser.add_argument('--latencies-ms',type=float,nargs='+',default=[0.1,1,10])
    args=parser.parse_args()
    require(not args.output.exists(),'Output must be new')
    require(len(set(args.latencies_ms))==len(args.latencies_ms) and all(math.isfinite(x) and x>=0 for x in args.latencies_ms),'Invalid scenarios')
    started=time.perf_counter()
    index,prepared,counts,payloads=index_payload(args.index)
    scan=json.loads(args.scan_benchmark.read_text())
    require(scan['scope']=='resident_scan_microbenchmark_not_search_latency' and scan['threads']==1,
            'Expected one-thread resident scan benchmark')
    require(scan['index_id']==index['artifact_id'] and scan['prepared_id']==prepared['artifact_id'] and
            scan['metric']=='squared_l2' and scan['dimension']==prepared['files']['database']['shape'][1],
            'Scan calibration identity/metric mismatch')
    scan_ns=scan['median_cpu_ns_per_vector']
    require(math.isfinite(scan_ns) and scan_ns>0,'Scan CPU coefficient must be positive')
    config_paths={p:(args.configs/f).resolve() for p,f in POLICY_CONFIGS.items()}
    configs={p:json.loads(f.read_text()) for p,f in config_paths.items()}
    budgets={c['total_budget_bytes'] for c in configs.values()}
    bandwidths={c['bandwidth_MiB_per_second'] for c in configs.values()}
    warmups={c['warmup_query_events'] for c in configs.values()}
    require(len(budgets)==len(bandwidths)==len(warmups)==1,'Policies require common budget, bandwidth and warmup')
    bandwidth=next(iter(bandwidths)); warmup=next(iter(warmups))
    traces={}; oracles={}
    for family in FAMILIES:
        path=args.workloads/family/'manifest.json'; trace=load_manifest(path)
        require(trace['parents']['index']==index['artifact_id'] and trace['parents']['prepared']==prepared['artifact_id'] and
                trace['parents']['query_pools']==scan['query_pools_id'],'Trace calibration/parent mismatch')
        traces[family]=(path,trace)
        oracles[family]=trace_expectations(path,trace,counts,payloads,warmup)
    prov=provenance(root,args.binary.resolve(),config_paths)
    prov['scan_benchmark_path']=str(args.scan_benchmark.resolve())
    prov['scan_benchmark_sha256']=digest(args.scan_benchmark)
    scan_binary=args.binary.parent/'harness-scan-benchmark'
    prov['scan_producer']=verify_scan_producer(scan,scan_binary)
    prov['scan_binary_sha256']=digest(scan_binary)
    scan_config=args.scan_benchmark.parent/'config.json'
    require(digest(scan_config)==scan['config_sha256'],'Scan configuration mismatch')
    prov['scan_config_sha256']=digest(scan_config)
    prov['cpu_model']=cpu_model()
    args.output.mkdir(parents=True)
    save_json(args.output/'provenance.json',prov)
    save_json(args.output/'scan-benchmark.json',scan)
    records=[]; rows=[]
    total=len(traces)*len(configs)*len(args.latencies_ms)
    for family,(trace_path,trace) in traces.items():
        for policy,template in configs.items():
            for latency in args.latencies_ms:
                label=f'latency-{latency:g}ms'
                config=dict(template,request_latency_ms=latency)
                cfg=args.output/'configs'/family/policy/(label+'.json')
                cfg.parent.mkdir(parents=True,exist_ok=True); save_json(cfg,config)
                out=args.output/'runs'/family/policy/label
                command=[str(args.binary),'replay','--config',str(cfg),'--index',str(args.index),'--trace',str(trace_path),'--output',str(out)]
                before=time.perf_counter()
                run=subprocess.run(command,capture_output=True,text=True)
                elapsed=time.perf_counter()-before
                cfg.with_suffix('.log').write_text(run.stdout+run.stderr)
                require(run.returncode==0,f'Replay failed: {cfg.with_suffix(".log")}')
                m=json.loads((out/'metrics.json').read_text())
                require(m['metric_definitions_version']=='h1_metrics_v2','CPU timing schema required')
                require(m['cost_model']['request_latency_ms']==latency and
                        m['cost_model']['bandwidth_MiB_per_second']==bandwidth,'Scenario mismatch')
                check_metrics(m,oracles[family],config,'scenario',index['artifact_id'],trace['artifact_id'],digest(cfg))
                require(digest(out/'config.json')==digest(cfg),'Runtime config mismatch')
                record=dict(family=family,policy=policy,request_latency_ms=latency,
                            bandwidth_MiB_per_second=bandwidth,total_budget_bytes=config['total_budget_bytes'],
                            trace_id=trace['artifact_id'],index_id=index['artifact_id'],config_sha256=digest(cfg),
                            metrics_path=str((out/'metrics.json').relative_to(args.output)),elapsed_seconds=elapsed,
                            empty_timing_bracket_median_cpu_ns=m['timing']['empty_bracket_median_cpu_ns'],
                            empty_timing_bracket_median_wall_ns=m['timing']['empty_bracket_median_wall_ns'])
                records.append(record)
                for split,windows in m['splits'].items():
                    for window,counters in windows.items():
                        components=cost_components(counters,latency,bandwidth,scan_ns)
                        require(math.isclose(components['modeled_fetch_ms'],counters['modeled_fetch_cost_ms'],rel_tol=1e-9,abs_tol=1e-7),'Cost reconstruction failed')
                        rows.append(record|dict(split=split,window=window)|counters|components)
                print(f'{len(records)}/{total} {family}/{policy}/{label}: checked',flush=True)
    require(digest(args.binary)==prov['binary_sha256'] and digest(args.scan_benchmark)==prov['scan_benchmark_sha256'] and
            digest(scan_binary)==prov['scan_binary_sha256'],'Binary/calibration changed during run')
    for path,sha in prov['source_build_config_sha256'].items():
        require(digest(path)==sha,f'Source/config/build changed: {path}')
    with (args.output/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    assumptions=[
        'Storage latencies are hypothetical; one serial request per nonempty miss, no I/O overlap or batching.',
        'Uniform scan CPU cost extrapolates a resident sequential squared-L2 kernel to all traced distances; no top-k or probe work included.',
        'Policy CPU timing is raw and timer-inclusive; wall time is separate and is not added again.',
        'Probe-selection CPU is unavailable in frozen H1 replay; populate the same metric for H2 when its selector executes.',
        'The partial serial sum is not measured or predicted end-to-end query latency.',
        'Memory is simulated payload plus allocated C++ policy storage, excluding allocator-private internals and process RSS.',
        'All scenarios replayed independently; TinyLFU uses the configured default, not validation tuning in this runner.']
    summary=dict(status='complete',scope='development_hypothetical_cost_scenarios',run_count=len(records),
                 metric_definitions=METRICS,assumptions=assumptions,scan_cpu_ns_per_distance=scan_ns,
                 warm_validation=[r for r in rows if r['split']=='validation' and r['window']=='warm'],
                 runs=records,elapsed_seconds=time.perf_counter()-started,active_effort='unmeasured')
    lines=['# Task 6 cost components','',*['- '+x for x in assumptions],'',
           '| Workload | Policy | Request ms (model) | Fetched MiB (counted) | Distances (trace-counted) | Policy CPU ms (measured) | Fetch ms (model) | Scan CPU ms (estimate) | Partial serial ms (estimate) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['warm_validation']:
        lines.append(f"| {r['family']} | {r['policy']} | {r['request_latency_ms']:g} | {r['fetched_bytes']/1048576:.2f} | {r['modeled_distance_evaluations']} | {r['measured_policy_cpu_ms']:.3f} | {r['modeled_fetch_ms']:.3f} | {r['estimated_scan_cpu_ms']:.3f} | {r['estimated_serial_fetch_scan_policy_ms']:.3f} |")
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    save_json(args.output/'summary.json',summary)


if __name__=='__main__':
    main()
