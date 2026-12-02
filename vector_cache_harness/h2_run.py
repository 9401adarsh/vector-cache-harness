"""Sequential fixed-snapshot H2 validation with independent accounting checks."""
import argparse
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time

from .artifacts import digest, load_array, load_manifest
from .capacity_check import FAMILIES, index_payload, provenance, require, save_json


def close(actual, expected, message):
    require(math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-9),message)


def freeze_manifest(path, manifest, frozen):
    frozen[str(path.resolve())] = digest(path)
    for entry in manifest['files'].values():
        frozen[str((path.parent/entry['path']).resolve())] = entry['sha256']


def source_events(path, trace, counts, payloads):
    events, seen_splits = [], set()
    previous_split, previous_id = None, None
    rows = 0
    with (path.parent/trace['files']['events']['path']).open(newline='') as ef, \
         (path.parent/trace['files']['accesses']['path']).open(newline='') as af:
        accesses = iter(csv.DictReader(af))
        for row in csv.DictReader(ef):
            event_id, qid, split = int(row['query_event_id']),int(row['query_vector_id']),row['split']
            require(split in ('train','validation'), 'Final-test events are not allowed')
            require(previous_id is None or event_id > previous_id, 'Event IDs must increase')
            previous_id = event_id
            if split != previous_split:
                require(split not in seen_splits,'Returning split')
                seen_splits.add(split); previous_split=split; position=0
            position += 1
            probes = []
            for rank in range(1,trace['settings']['nprobes']+1):
                access = next(accesses,None)
                require(access is not None,'Missing source access')
                p = int(access['partition_id'])
                require(int(access['query_event_id']) == event_id and int(access['probe_rank']) == rank,
                        'Source event/rank mismatch')
                require(0 <= p < len(payloads) and p not in probes,'Invalid/duplicate source probe')
                require(int(access['payload_bytes']) == payloads[p] and int(access['vector_count']) == counts[p],
                        'Source payload/count mismatch')
                probes.append(p); rows += 1
            events.append(dict(id=event_id,qid=qid,split=split,position=position,probes=probes))
        require(next(accesses,None) is None and rows == trace['settings']['row_count'],'Source row coverage mismatch')
    require(seen_splits == {'train','validation'},'Both development splits are required')
    if 'split_events' in trace['settings']:
        require([sum(e['split']==s for e in events) for s in ('train','validation')] == trace['settings']['split_events'],
                'Source split count mismatch')
    return events


def selected_positions(events, config):
    count = sum(e['split']=='validation' for e in events)
    warmup = config['warmup_query_events']
    if 'evaluation_positions' in config:
        positions = set(config['evaluation_positions'])
    else:
        samples, available = config['evaluation_queries'],count-warmup
        require(0 < samples <= available,'Invalid evaluation sample count')
        positions = {warmup+1+(0 if samples==1 else i*(available-1)//(samples-1)) for i in range(samples)}
    require(positions and all(warmup < p <= count for p in positions),'Invalid evaluation positions')
    return positions


def configuration_keys(config):
    keys = []
    for probes in config['probe_counts']:
        keys.append(('nearest',probes,0,1))
        keys.extend(('geometric',probes,0,alpha) for alpha in config['geometric_alphas'])
        keys.extend(('cost_aware',probes,weight,1) for weight in config['lambdas'])
    require(len(set(keys)) == len(keys),'Duplicate selector configurations')
    return keys


def verify_run(result, config, config_hash, index, trace, reference, events, counts, payloads,
               centers, query_vectors, truth_by_id, row_partition):
    require(result['status']=='complete' and result['final_test_used'] is False,'Incomplete or final-test run')
    require(result['index_id']==index['artifact_id'] and result['trace_id']==trace['artifact_id'] and
            result['reference_id']==reference['artifact_id'] and result['config_sha256']==config_hash,
            'H2 input identity mismatch')
    require(result['config']==config,'Runtime configuration mismatch')
    budget,metadata,capacity = result['total_budget_bytes'],result['policy_metadata_bytes'],result['payload_capacity_bytes']
    require(budget==config['total_budget_bytes'] and metadata+capacity==budget,'Total-memory budget mismatch')
    require(metadata==result['lru_metadata_bytes']+result['selector_workspace_bytes'],'Metadata components mismatch')
    positions = selected_positions(events,config)
    wanted = [e for e in events if e['split']=='validation' and e['position'] in positions]
    require(result['evaluated_queries']==len(wanted)==len(result['queries']),'Evaluation coverage mismatch')
    calibration = result['calibration']
    require(calibration['source']=='preceding_training_queries_only','Wrong calibration source')
    first_distinct, seen_queries = [],set()
    for event in events:
        if event['split'] != 'train': break
        if event['qid'] not in seen_queries:
            first_distinct.append(event); seen_queries.add(event['qid'])
        if len(first_distinct)==config['calibration_queries']: break
    require(len(first_distinct)==len(calibration['samples'])==config['calibration_queries'],'Calibration sample count mismatch')
    scan_samples=[]
    for actual,event in zip(calibration['samples'],first_distinct):
        require((actual['query_event_id'],actual['query_vector_id'])==(event['id'],event['qid']),
                'Calibration was not the first distinct training queries')
        require(actual['vectors']==sum(counts) and actual['cpu_ns']>=0,'Invalid calibration accounting')
        close(actual['ns_per_vector'],actual['cpu_ns']/sum(counts),'Calibration units mismatch')
        scan_samples.append(actual['ns_per_vector'])
    scan_samples.sort(); middle=len(scan_samples)//2
    median=(scan_samples[(len(scan_samples)-1)//2]+scan_samples[middle])/2
    close(calibration['median_cpu_ns_per_vector'],median,'Calibration median mismatch')
    snapshots, resident, resident_bytes, peak, split = {},OrderedDict(),0,0,None
    for event in events:
        if event['split'] != split:
            split=event['split']; resident.clear(); resident_bytes=0
        if split=='validation' and event['position'] in positions:
            snapshots[event['id']] = (set(resident),resident_bytes)
        for p in event['probes']:
            size=payloads[p]
            if not size: continue
            if p in resident:
                resident.move_to_end(p)
            elif size <= capacity:
                while resident_bytes+size > capacity:
                    victim,_=resident.popitem(last=False); resident_bytes-=payloads[victim]
                resident[p]=None; resident_bytes+=size
            peak=max(peak,resident_bytes)
            require(resident_bytes<=capacity,'Independent LRU exceeded payload allowance')
    require(result['peak_resident_payload_bytes']==peak,'Per-access cache peak mismatch')
    keys=configuration_keys(config); totals={key:[] for key in keys}
    k=config['k']; table_cpu=0
    for actual,event in zip(result['queries'],wanted):
        require((actual['query_event_id'],actual['query_vector_id'],actual['split_query_index'])==
                (event['id'],event['qid'],event['position']),'Evaluated query identity mismatch')
        snapshot,resident_bytes=snapshots[event['id']]
        require(len(actual['snapshot'])==len(set(actual['snapshot'])) and set(actual['snapshot'])==snapshot and
                actual['snapshot_payload_bytes']==resident_bytes,'Pre-query LRU snapshot mismatch')
        require(actual['all_partitions_exact'] is True,'All-partition exact check did not pass')
        require(actual['table_build_vector_comparisons']==sum(counts),'Evaluation scan accounting mismatch')
        table_cpu+=actual['table_build_scan_cpu_ns']
        vector=query_vectors[event['qid']]
        distances=[]
        for centroid in centers:
            distance=0.0
            for x,y in zip(centroid,vector):
                if index['settings']['metric']=='cosine':distance+=float(x)*float(y)
                else:
                    delta=float(x)-float(y); distance+=delta*delta
            if index["settings"]["metric"]=="cosine":
                distance=min(2.0,max(0.0,1.0-distance)) if counts[len(distances)] and any(float(v)!=0 for v in centroid) else float("inf")
            distances.append(distance)
        ranked=sorted((p for p in range(len(payloads)) if math.isfinite(distances[p])),key=lambda p:(distances[p],p))
        expected_truth=truth_by_id[event['qid']]
        require(len(expected_truth)==k and len(set(expected_truth))==k,'Invalid exact-reference row')
        observed_keys=[(e['strategy'],e['requested_probes'],e['lambda'],e['alpha']) for e in actual['evaluations']]
        require(observed_keys==keys,'Selector grid coverage/order mismatch')
        for evaluation,key in zip(actual['evaluations'],keys):
            strategy,probes,weight,alpha=key
            selected=evaluation['selected_partitions']
            require(selected and len(set(selected))==len(selected) and all(0<=p<len(payloads) for p in selected),
                    'Invalid selected partition set')
            require(selected==sorted(selected,key=lambda p:(distances[p],p)),'Selected probes are not centroid ordered')
            if strategy=='nearest' or (strategy=='cost_aware' and weight==0):
                require(selected==ranked[:probes],'Nearest/lambda-zero probe mismatch')
            elif strategy=='geometric':
                require(selected==[p for p in ranked[:probes] if distances[p]<=alpha*distances[ranked[0]]],
                        'Geometric cutoff mismatch')
            else:
                pool=ranked[:min(len(payloads),max(4*probes,32))]
                require(len(selected)==probes and ranked[0] in selected and set(selected)<=set(pool),
                        'Cost-aware candidate pool/probe count mismatch')
            returned=evaluation['returned_ids']; vectors=sum(counts[p] for p in selected)
            require(len(returned)==min(k,vectors) and len(set(returned))==len(returned),'Returned top-k coverage mismatch')
            require(all(row_partition.get(i) in selected for i in returned),'Returned ID outside selected partitions')
            close(evaluation['recall_at_k'],len(set(returned)&set(expected_truth))/k,'Recall accounting mismatch')
            if len(selected)==len(payloads): require(returned==expected_truth,'All-probe output differs from exact reference')
            missing=[p for p in selected if payloads[p] and p not in snapshot]
            fetched=sum(payloads[p] for p in missing)
            require(evaluation['misses']==len(missing) and evaluation['fetched_bytes']==fetched,'Miss-byte accounting mismatch')
            require(evaluation['vector_comparisons']==vectors and evaluation['local_topk_entries_merged']==
                    sum(min(k,counts[p]) for p in selected),'Selected scan/merge work mismatch')
            close(evaluation['modeled_fetch_cost_ms'],len(missing)*config['request_latency_ms']+
                  fetched/1048576/config['bandwidth_MiB_per_second']*1000,'Modeled fetch units mismatch')
            close(evaluation['modeled_scan_cost_ms'],vectors*median/1e6,'Modeled scan units mismatch')
            require(evaluation['probe_selection_cpu_ns']==actual['centroid_cpu_ns']+evaluation['selector_only_cpu_ns'],
                    'Probe CPU components mismatch')
            require(all(evaluation[key]>=0 for key in ('probe_selection_cpu_ns','selector_only_cpu_ns','merge_cpu_ns')),
                    'Negative CPU counter')
            totals[key].append(evaluation)
    require(result['evaluation_table_vector_comparisons']==len(wanted)*sum(counts) and
            result['evaluation_table_build_cpu_ns']==table_cpu,'Evaluation table totals mismatch')
    aggregates=[]
    for (strategy,probes,weight,alpha),evaluations in totals.items():
        row=dict(strategy=strategy,requested_probes=probes,lambda_=weight,alpha=alpha,
                 evaluated_queries=len(evaluations),mean_recall_at_k=sum(e['recall_at_k'] for e in evaluations)/len(evaluations),
                 mean_selected_probes=sum(len(e['selected_partitions']) for e in evaluations)/len(evaluations))
        row['lambda']=row.pop('lambda_')
        for field in ('misses','fetched_bytes','vector_comparisons','local_topk_entries_merged',
                      'modeled_fetch_cost_ms','modeled_scan_cost_ms','probe_selection_cpu_ns','selector_only_cpu_ns','merge_cpu_ns'):
            row['total_'+field]=sum(e[field] for e in evaluations)
        row['mean_fetched_bytes']=row['total_fetched_bytes']/len(evaluations)
        aggregates.append(row)
    return aggregates


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('index','workloads','reference','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--config',type=Path,default=root/'configs/h2-fixed.json')
    p.add_argument('--binary',type=Path,default=root/'build/harness-h2')
    args=p.parse_args()
    for name in ('index','workloads','reference','output','config','binary'): setattr(args,name,getattr(args,name).resolve())
    require(not args.output.exists(),'Output must be new')
    started=time.perf_counter(); config=json.loads(args.config.read_text()); config_hash=digest(args.config)
    index,prepared,counts,payloads=index_payload(args.index)
    pp=args.index.parent/index['settings']['prepared_manifest']; frozen={}
    freeze_manifest(args.index,index,frozen);freeze_manifest(pp,prepared,frozen)
    reference=load_manifest(args.reference);freeze_manifest(args.reference,reference,frozen)
    require(reference['kind']=='exact_reference' and reference['settings']['metric']==index['settings']['metric'] and index['settings']['metric'] in ('squared_l2','cosine') and
            reference['settings']['k']==config['k'] and reference['parents']['prepared']==prepared['artifact_id'],
            'Wrong exact reference')
    centers=load_array(args.index,index,'centroids')
    qids=load_array(pp,prepared,'query_ids'); query_data=load_array(pp,prepared,'queries')
    query_vectors={int(qid):query_data[i] for i,qid in enumerate(qids)}
    require(len(query_vectors)==len(qids),'Duplicate query IDs')
    rq=load_array(args.reference,reference,'query_ids');rn=load_array(args.reference,reference,'neighbor_ids')
    truth_by_id={int(qid):[int(v) for v in rn[i]] for i,qid in enumerate(rq)}
    require(len(truth_by_id)==len(rq),'Duplicate reference query IDs')
    rowids=load_array(pp,prepared,'database_ids');members=load_array(args.index,index,'members')
    row_partition={}; offset=0
    for partition,count in enumerate(counts):
        for row in members[offset:offset+count]: row_partition[int(rowids[int(row)])]=partition
        offset+=count
    require(len(row_partition)==len(rowids),'Missing/duplicate index IDs')
    inputs={}
    for family in FAMILIES:
        tp=args.workloads/family/'manifest.json';trace=load_manifest(tp);freeze_manifest(tp,trace,frozen)
        require(trace['kind']=='h1_workload_trace' and trace['settings']['metric']==index['settings']['metric'] and
                trace['parents']['index']==index['artifact_id'] and trace['parents']['prepared']==prepared['artifact_id'] and
                trace['parents']['query_pools']==reference['parents']['query_pools'],'Trace/reference identity mismatch')
        events=source_events(tp,trace,counts,payloads)
        require(all(e['qid'] in query_vectors for e in events),'Trace query missing from prepared data')
        inputs[family]=(tp,trace,events)
    prov=provenance(root,args.binary,{'h2':args.config})
    prov.update(input_sha256=frozen,started_at_utc=datetime.now(timezone.utc).isoformat(),
                scope='fixed_snapshot_validation_pilot_not_matched_recall_conclusion')
    args.output.mkdir(parents=True,exist_ok=False);save_json(args.output/'provenance.json',prov)
    aggregates=[]; runs=[]
    for number,(family,(tp,trace,events)) in enumerate(inputs.items(),1):
        dest=args.output/'runs'/family;run_started=time.perf_counter()
        command=[str(args.binary),'--config',str(args.config),'--index',str(args.index),
                 '--trace',str(tp),'--reference',str(args.reference),'--output',str(dest)]
        result=subprocess.run(command,capture_output=True,text=True)
        (args.output/(family+'.log')).write_text(result.stdout+result.stderr)
        require(result.returncode==0,f'H2 failed: see {args.output/(family+".log")}')
        elapsed=time.perf_counter()-run_started
        output=json.loads((dest/'h2.json').read_text())
        require(digest(dest/'config.json')==config_hash,'Saved config mismatch')
        rows=verify_run(output,config,config_hash,index,trace,reference,events,counts,payloads,
                        centers,query_vectors,truth_by_id,row_partition)
        aggregates.extend(dict(family=family,**row) for row in rows)
        runs.append(dict(family=family,result_path=str((dest/'h2.json').relative_to(args.output)),
                         trace_id=trace['artifact_id'],elapsed_seconds=elapsed,checks='passed',
                         evaluated_queries=output['evaluated_queries']))
        print(f'{number}/4 {family}: {output["evaluated_queries"]} queries, {len(rows)} configurations checked ({elapsed:.3f}s)',flush=True)
    require(len(aggregates)==len(FAMILIES)*len(configuration_keys(config)),'Aggregate grid coverage mismatch')
    require(digest(args.binary)==prov['binary_sha256'],'Binary changed during runs')
    for path,sha in (prov['source_build_config_sha256']|frozen).items():
        require(digest(path)==sha,'Source/build/config/input changed: '+path)
    with (args.output/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregates[0]));writer.writeheader();writer.writerows(aggregates)
    save_json(args.output/'summary.json',dict(status='complete',scope='h2_fixed_snapshot_validation_pilot',
        final_test_used=False,matched_recall_conclusion=False,index_id=index['artifact_id'],reference_id=reference['artifact_id'],
        config_sha256=config_hash,runs=runs,aggregate_rows=len(aggregates),aggregates=aggregates,
        aggregation='Each row averages recall over the same evaluated queries; total_* sums work/cost/time over those queries.',
        provenance_path='provenance.json',metrics_csv='metrics.csv',elapsed_seconds=time.perf_counter()-started,
        active_effort='unmeasured',finished_at_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__': main()
