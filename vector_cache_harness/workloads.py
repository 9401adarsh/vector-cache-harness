"""Development workloads with explicitly configured hotspot repetition; no cache decisions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .artifacts import load_manifest, load_array, write_manifest, file_entry, digest
from .metrics import distances as metric_distances

FAMILIES = ["random_distinct", "stationary_hotspots", "shifting_hotspots", "nearby_distinct"]


def generate(family, queries, query_ids, regions, count, seed, hotsets=None,
             hot_share=.8, shift_interval=200, nearby_candidates=10, event_offset=0, allow_repeats=False, metric="squared_l2"):
    repeat_hotspots=allow_repeats and family in ("stationary_hotspots","shifting_hotspots")
    if (count>len(query_ids) and not repeat_hotspots) or len(np.unique(query_ids))!=len(query_ids):
        raise ValueError("Insufficient distinct query IDs")
    rng=np.random.default_rng(seed)
    available=np.ones(len(query_ids),dtype=bool)
    if family=="random_distinct":
        return query_ids[rng.choice(len(query_ids),count,replace=False)]
    selected=[]
    if family=="nearby_distinct":
        current=int(rng.integers(len(query_ids)))
        for _ in range(count):
            selected.append(current); available[current]=False
            if len(selected)==count: break
            candidates=np.flatnonzero(available)
            ds=metric_distances(queries[candidates],queries[current],metric)
            nearest=np.lexsort((query_ids[candidates],ds))[:nearby_candidates]
            current=int(candidates[int(rng.choice(nearest))])
    elif family in ["stationary_hotspots","shifting_hotspots"]:
        step=count if family=="stationary_hotspots" else shift_interval
        for begin in range(0,count,step):
            n=min(step,count-begin)
            phase=0 if family=="stationary_hotspots" else ((event_offset+begin)//shift_interval)%len(hotsets)
            is_hot=np.isin(regions,hotsets[phase]); hot_count=int(round(n*hot_share))
            hot=np.flatnonzero(available & is_hot); cold=np.flatnonzero(available & ~is_hot)
            if repeat_hotspots:
                hot=np.flatnonzero(is_hot); cold=np.flatnonzero(~is_hot)
            if not repeat_hotspots and (len(hot)<hot_count or len(cold)<n-hot_count):
                raise ValueError(f"Insufficient unused queries in phase {phase}; no repetition fallback")
            picks=np.concatenate([rng.choice(hot,hot_count,replace=repeat_hotspots),rng.choice(cold,n-hot_count,replace=repeat_hotspots)])
            rng.shuffle(picks); available[picks]=False; selected.extend(picks.tolist())
    else:
        raise ValueError("Unknown workload family")
    return query_ids[np.asarray(selected,dtype=np.int64)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--pools",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text()); profile=config["profiles"]["pilot"]
    index=load_manifest(args.index); pp=args.index.parent/index["settings"]["prepared_manifest"]
    prepared=load_manifest(pp); pools=load_manifest(args.pools)
    if index["parents"]["prepared"]!=prepared["artifact_id"] or pools["parents"]["prepared"]!=prepared["artifact_id"]:
        raise ValueError("Mismatched prepared/index/pools identities")
    metric=index["settings"]["metric"]
    if metric not in ("squared_l2","cosine") or prepared["settings"]["metric"]!=metric: raise ValueError("Unsupported/mismatched metric")
    q=load_array(pp,prepared,"queries"); qids=load_array(pp,prepared,"query_ids")
    centers=load_array(args.index,index,"centroids"); offsets=load_array(args.index,index,"offsets")
    counts=np.diff(offsets); payload=counts*(4*q.shape[1]+8)
    if len(centers)!=profile["index"]["partitions"]: raise ValueError("Index/profile partition mismatch")
    nprobe=config["search"]["nprobes"]; seed=profile["workload_seeds"][0]
    eligible=np.flatnonzero((counts>0)&np.any(centers!=0,axis=1)) if metric=="cosine" else np.arange(len(centers))
    if nprobe>len(eligible):raise ValueError("Too few eligible probe centroids")
    def probe_distances(vector):
        ds=metric_distances(centers,vector,metric)
        if metric=="cosine":ds[~np.isin(np.arange(len(centers)),eligible)]=np.inf
        return ds
    region_order=np.random.default_rng(seed).permutation(eligible)
    hot_count=profile["hot_regions"]
    if metric=="squared_l2" and len(centers)%hot_count: raise ValueError("Pilot requires complete disjoint hotspot sets")
    hotsets=[region_order[a:a+hot_count].tolist() for a in range(0,len(eligible),hot_count)]
    id_to_row={int(i):a for a,i in enumerate(qids)}
    # Materialize only training/validation queries; do not inspect test geometry.
    split_data=[]
    for name,event_count in zip(["train","validation"],profile["split_events"][:2]):
        pool_ids=load_array(args.pools,pools,name)
        rows=np.asarray([id_to_row[int(i)] for i in pool_ids]); vectors=q[rows]
        regions=[]
        for start in range(0,len(vectors),256):
            if metric=="squared_l2":
                ds=np.sum((vectors[start:start+256,None,:]-centers[None,:,:])**2,axis=2,dtype=np.float32)
                regions.extend(np.argmin(ds,axis=1).tolist())
            else:
                regions.extend(int(np.argmin(probe_distances(v))) for v in vectors[start:start+256])
        split_data.append((name,event_count,pool_ids,vectors,np.asarray(regions)))
    args.output.mkdir(parents=True,exist_ok=False)
    for family_id,family in enumerate(FAMILIES):
        repeat_hotspots=bool(profile.get("hotspot_allow_repeats",False)) and "hotspots" in family
        root=args.output/family;root.mkdir()
        event_rows=[]; trace_rows=[]; summaries={}; event_offset=0
        for split_id,(name,count,pool_ids,vectors,regions) in enumerate(split_data):
            stream_seed=np.random.SeedSequence([seed,family_id,split_id])
            chosen=generate(family,vectors,pool_ids,regions,count,stream_seed,hotsets,
                profile["hot_event_fraction"],profile["shift_period_query_events"],
                profile["nearby_neighbor_candidates"],event_offset,allow_repeats=repeat_hotspots,metric=metric)
            local={int(i):a for a,i in enumerate(pool_ids)}
            seen=set(); probe_sets=[]; steps=[]; hot_hits=0; partition_accesses=np.zeros(len(centers),dtype=int)
            previous=None
            for pos,query_id in enumerate(chosen):
                if int(query_id) in seen and not repeat_hotspots: raise RuntimeError("Repeated query ID")
                seen.add(int(query_id)); row=local[int(query_id)]; vector=vectors[row]
                event=event_offset+pos+1; event_rows.append([event,int(query_id),name])
                ds=probe_distances(vector)
                probes=np.lexsort((np.arange(len(centers)),ds))[:nprobe]
                probe_sets.append(set(probes.tolist())); partition_accesses[probes]+=1
                for rank,partition in enumerate(probes,1):
                    trace_rows.append([event,int(partition),rank,repr(float(ds[partition])),int(payload[partition]),int(counts[partition])])
                if previous is not None: steps.append(float(metric_distances(vector[None,:],previous,metric)[0]))
                previous=vector
                phase=0 if family!="shifting_hotspots" else ((event-1)//profile["shift_period_query_events"])%len(hotsets)
                hot_hits+=int(regions[row] in hotsets[phase])
            overlap=[len(a&b)/nprobe for a,b in zip(probe_sets,probe_sets[1:])]
            summaries[name]={"events":count,"unique_query_ids":len(seen),"exact_id_repeats":count-len(seen),
                "repeat_fraction":(count-len(seen))/count,
                "hot_fraction":hot_hits/count if "hotspots" in family else None,
                "mean_consecutive_probe_overlap_fraction":float(np.mean(overlap)),
                ("mean_consecutive_query_squared_distance" if metric=="squared_l2" else "mean_consecutive_query_cosine_distance"):float(np.mean(steps)),
                "partition_access_counts":partition_accesses.tolist()}
            event_offset+=count
        for filename,header,rows in [("events.csv",["query_event_id","query_vector_id","split"],event_rows),
            ("accesses.csv",["query_event_id","partition_id","probe_rank","centroid_distance","payload_bytes","vector_count"],trace_rows)]:
            with (root/filename).open("w",newline="") as f:
                writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)
        settings={"family":family,"generator_version":3,
                  "sampling":"with_replacement_hot_cold" if repeat_hotspots else "without_replacement",
                  "variant":family+("_repeats" if repeat_hotspots else ""),
                  "exact_repeats_allowed":repeat_hotspots,"generator_sha256":digest(Path(__file__)),
                  "seed":seed,"rng":"NumPy default_rng PCG64, SeedSequence(seed,family_index,split_index)",
                  "hotsets":hotsets,"hot_share":profile["hot_event_fraction"],
                  "shift_interval":profile["shift_period_query_events"],"shift_phase_origin":"first training event",
                  "nearby_candidates":profile["nearby_neighbor_candidates"],"nprobes":nprobe,
                  "split_events":profile["split_events"][:2],"metric":metric,
                  "test_generated":False,"history_reset":"each_split","row_count":len(trace_rows),
                  "config_sha256":digest(args.config)}
        files={"events":file_entry(root/"events.csv"),"accesses":file_entry(root/"accesses.csv")}
        manifest,_=write_manifest(root,"h1_workload_trace",files,settings,
            {"index":index["artifact_id"],"prepared":prepared["artifact_id"],"query_pools":pools["artifact_id"]})
        (root/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
        print(f"{family}: {len(event_rows)} distinct events, {len(trace_rows)} accesses; {manifest}",flush=True)


if __name__=="__main__": main()
