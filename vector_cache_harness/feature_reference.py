"""Independent offline oracle for causal H1 features and separate future-reuse labels."""
from bisect import bisect_left, bisect_right
from collections import deque
import csv
import math
from pathlib import Path

import numpy as np
from .artifacts import load_array, load_manifest

FEATURE_NAMES = ['unseen','log_recency','log_prior_count','log_count_short','log_count_medium',
                 'log_count_long','log_payload_bytes','log_canonical_fetch_ms','probe_rank',
                 'mean_previous_rank','relative_centroid_distance','mean_previous_distance',
                 'coaccess_mean','coaccess_max','spatial_activity']


def _trace_queries(trace_path):
    path = Path(trace_path)
    trace = load_manifest(path)
    if trace['kind'] != 'h1_workload_trace':
        raise ValueError('Expected H1 trace')
    queries, closed_splits = [], set()
    previous_split = None
    previous_event = None
    rows = 0
    with (path.parent/trace['files']['events']['path']).open(newline='') as ef, \
         (path.parent/trace['files']['accesses']['path']).open(newline='') as af:
        accesses = iter(csv.DictReader(af))
        for event in csv.DictReader(ef):
            event_id, split = int(event['query_event_id']), event['split']
            if split not in ('train','validation') or (previous_event is not None and event_id <= previous_event):
                raise ValueError('Invalid split/event order')
            previous_event = event_id
            if split != previous_split:
                if split in closed_splits:
                    raise ValueError('Returning split')
                closed_splits.add(split)
                previous_split, position = split, 0
            position += 1
            probes = []
            for rank in range(1,trace['settings']['nprobes']+1):
                access = next(accesses,None)
                if access is None or int(access['query_event_id']) != event_id or int(access['probe_rank']) != rank:
                    raise ValueError('Incomplete or misordered probes')
                probe = dict(partition_id=int(access['partition_id']),probe_rank=rank,
                             centroid_distance=float(access['centroid_distance']),
                             payload_bytes=int(access['payload_bytes']),vector_count=int(access['vector_count']))
                if not math.isfinite(probe['centroid_distance']) or probe['centroid_distance'] < 0:
                    raise ValueError('Invalid centroid distance')
                probes.append(probe)
                rows += 1
            if len({p['partition_id'] for p in probes}) != len(probes):
                raise ValueError('Duplicate query partition')
            if [(p['centroid_distance'],p['partition_id']) for p in probes] != sorted(
                    (p['centroid_distance'],p['partition_id']) for p in probes):
                raise ValueError('Probe distance order mismatch')
            queries.append(dict(query_event_id=event_id,split=split,split_query_index=position,probes=probes))
        if next(accesses,None) is not None or rows != trace['settings']['row_count']:
            raise ValueError('Trace coverage mismatch')
    return trace, queries


def export_reference(index_path, trace_path, config):
    """Return ordered feature rows; no future labels enter this function's state.

    History stores completed accesses only. The unbounded Python lists are an
    offline correctness oracle, not a runtime policy memory implementation.
    """
    index_path = Path(index_path)
    index = load_manifest(index_path)
    prepared_path = index_path.parent/index['settings']['prepared_manifest']
    prepared = load_manifest(prepared_path)
    trace, queries = _trace_queries(trace_path)
    if (index['kind'] != 'index' or prepared['kind'] != 'prepared' or
            index['settings']['metric'] not in ('squared_l2','cosine') or
            prepared['settings']['metric'] != index['settings']['metric'] or
            trace['settings']['metric'] != index['settings']['metric'] or
            index['parents']['prepared'] != prepared['artifact_id'] or
            trace['parents']['index'] != index['artifact_id'] or
            trace['parents']['prepared'] != prepared['artifact_id']):
        raise ValueError('Feature input identity/metric mismatch')
    rows, dimensions = prepared['files']['database']['shape']
    offsets = [int(v) for v in load_array(index_path,index,'offsets')]
    n = index['settings']['partitions']
    if len(offsets) != n+1 or offsets[0] != 0 or offsets[-1] != rows or offsets != sorted(offsets):
        raise ValueError('Invalid partition offsets')
    counts = [b-a for a,b in zip(offsets,offsets[1:])]
    payloads = [count*(4*dimensions+8) for count in counts]
    centers = np.asarray(load_array(index_path,index,'centroids'),dtype=np.float64)
    if centers.shape != (n,dimensions) or not np.isfinite(centers).all():
        raise ValueError('Invalid centroids')
    metric=index['settings']['metric']
    active_partitions = [p for p,size in enumerate(payloads) if size and (metric!='cosine' or np.any(centers[p]!=0))]
    neighbors = {}
    for p in active_partitions:
        distances = {}
        for other in active_partitions:
            if other == p:
                continue
            # Preserve the runtime's coordinate order and binary64 rounding.
            # NumPy's pairwise reduction can change near-equal neighbor ordering.
            squared_distance = 0.0
            for coordinate in range(dimensions):
                if metric=="cosine":
                    squared_distance += float(centers[p,coordinate])*float(centers[other,coordinate])
                else:
                    delta = float(centers[p,coordinate])-float(centers[other,coordinate])
                    squared_distance += delta*delta
            distances[other] = min(2.0,max(0.0,1.0-squared_distance)) if metric=="cosine" else squared_distance
        neighbors[p] = sorted(distances,key=lambda other:(distances[other],other))[:config['spatial_neighbors']]
    windows = config['windows']
    if len(windows) != 3:
        raise ValueError('Three history windows required')
    sentinel = config['profile_query_events']+1
    result = []
    split = None
    for query in queries:
        if query['split'] != split:
            split = query['split']
            history = [[] for _ in range(n)]
            previous = [deque(maxlen=config['previous_accesses']) for _ in range(n)]
            partners = [{} for _ in range(n)]
        t = query['split_query_index']
        available = min(config['activity_window'],t-1)
        def activity(p):
            return ((len(history[p])-bisect_left(history[p],t-config['activity_window']))/available
                    if available else 0.0)
        probes = query['probes']
        dmin = min(p['centroid_distance'] for p in probes)
        dmax = max(p['centroid_distance'] for p in probes)
        updates = []
        for probe in probes:
            p = probe['partition_id']
            if not 0 <= p < n or probe['payload_bytes'] != payloads[p] or probe['vector_count'] != counts[p]:
                raise ValueError('Probe partition/payload/count mismatch')
            if not payloads[p]:
                continue
            rank = (probe['probe_rank']-1)/max(len(probes)-1,1)
            gap = (probe['centroid_distance']-dmin)/max(dmax-dmin,config['epsilon'])
            seen = bool(history[p])
            recency = t-history[p][-1] if seen else sentinel
            recent_counts = [len(history[p])-bisect_left(history[p],t-window) for window in windows]
            past_rank = sum(r for r,_ in previous[p])/len(previous[p]) if previous[p] else 0.0
            past_gap = sum(g for _,g in previous[p])/len(previous[p]) if previous[p] else 0.0
            partner_activity = [activity(other) for other in partners[p]]
            spatial_activity = [activity(other) for other in neighbors[p]]
            canonical_ms = 1+payloads[p]/(100*1048576)*1000
            features = [float(not seen),math.log1p(recency),math.log1p(len(history[p])),
                        *(math.log1p(count) for count in recent_counts),math.log1p(payloads[p]),
                        math.log1p(canonical_ms),rank,past_rank,gap,past_gap,
                        sum(partner_activity)/len(partner_activity) if partner_activity else 0.0,
                        max(partner_activity,default=0.0),
                        sum(spatial_activity)/len(spatial_activity) if spatial_activity else 0.0]
            result.append(dict(query_event_id=query['query_event_id'],partition_id=p,split=split,
                               split_query_index=t,features=features))
            updates.append((p,rank,gap))
        # Batch commit: not even another row of the same query can affect a feature.
        current = [p for p,_,_ in updates]
        for p,rank,gap in updates:
            history[p].append(t)
            previous[p].append((rank,gap))
            partners[p].update({other:t for other in current if other != p})
            newest = sorted(partners[p],key=lambda other:(partners[p][other],other),reverse=True)
            partners[p] = {other:partners[p][other] for other in newest[:config['partner_capacity']]}
    return {'feature_names':list(FEATURE_NAMES),'rows':result}


def labels_for_rows(rows, trace_path, horizon=100):
    """Offline label: reuse in positions t+1..t+H; -1 unless all H queries exist."""
    if horizon < 1:
        raise ValueError('Positive label horizon required')
    _, queries = _trace_queries(trace_path)
    lengths, positions, accesses = {}, {}, {}
    for query in queries:
        split, t = query['split'], query['split_query_index']
        lengths[split] = t
        positions[query['query_event_id']] = (split,t)
        for probe in query['probes']:
            if probe['payload_bytes']:
                accesses.setdefault((split,probe['partition_id']),[]).append(t)
    labels = np.full(len(rows),-1,dtype=np.int8)
    for i,row in enumerate(rows):
        split,t = positions[row['query_event_id']]
        if split != row['split'] or t != row['split_query_index']:
            raise ValueError('Feature-row identity does not match label trace')
        times = accesses.get((split,row['partition_id']),[])
        current = bisect_left(times,t)
        if current == len(times) or times[current] != t:
            raise ValueError('Feature row is not a nonempty trace access')
        if t+horizon <= lengths[split]:
            next_access = bisect_right(times,t)
            labels[i] = int(next_access < len(times) and times[next_access] <= t+horizon)
    return labels
