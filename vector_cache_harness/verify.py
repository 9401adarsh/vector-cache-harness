"""Independent exhaustive correctness checks; never policy inputs."""
import argparse
import json
import time
from pathlib import Path
import faiss
import numpy as np
from .artifacts import load_manifest, load_array


def exact_topk(database, row_ids, query, k=10, chunk_rows=10000, metric="squared_l2"):
    best_ids = np.empty(0, dtype=np.uint64)
    best_scores = np.empty(0, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64)
    for start in range(0, len(database), chunk_rows):
        block = np.asarray(database[start:start+chunk_rows], dtype=np.float64)
        if metric=='cosine':
            scores=np.zeros(len(block),dtype=np.float64)
            for coordinate in range(block.shape[1]):scores+=block[:,coordinate]*q[coordinate]
            scores=np.clip(1-scores,0,2)
        elif metric=='squared_l2':
            delta = block - q
            scores = np.einsum("ij,ij->i", delta, delta)
        else:raise ValueError('Unsupported metric')
        ids = np.asarray(row_ids[start:start+chunk_rows], dtype=np.uint64)
        local = np.lexsort((ids,scores))[:k]
        best_ids = np.concatenate((best_ids, ids[local]))
        best_scores = np.concatenate((best_scores, scores[local]))
        order = np.lexsort((best_ids,best_scores))[:k]
        best_ids,best_scores = best_ids[order],best_scores[order]
    return best_ids,best_scores


def native_topk_with_ties(native, query, original_ids, k=10):
    q = np.ascontiguousarray(query.reshape(1,-1), dtype=np.float32)
    scores, positions = native.search(q, k)
    if np.any(positions < 0):
        raise RuntimeError("Not enough search candidates")
    # Include ALL candidates at the kth distance before imposing original-ID ties.
    radius = float(np.nextafter(scores[0,-1],np.float32(np.inf)))
    _, all_scores, all_positions = native.range_search(q, radius)
    ids = original_ids[all_positions]
    order = np.lexsort((ids,all_scores))[:k]
    return ids[order],all_scores[order]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--queries",type=int,default=10)
    args=parser.parse_args()
    if not 1 <= args.queries <= 6000:
        raise ValueError("Correctness command is restricted to the first 6000 development query rows")
    started=time.perf_counter()
    m=load_manifest(args.index)
    parent_path=args.index.parent/m["settings"]["prepared_manifest"]
    p=load_manifest(parent_path)
    if p["artifact_id"]!=m["parents"]["prepared"] or m["settings"]["metric"] not in ("squared_l2","cosine"):
        raise ValueError("Incompatible index/parent")
    x=load_array(parent_path,p,"database")
    ids=load_array(parent_path,p,"database_ids")
    queries=load_array(parent_path,p,"queries")
    query_ids=load_array(parent_path,p,"query_ids")
    centroids=load_array(args.index,m,"centroids")
    offsets=load_array(args.index,m,"offsets")
    members=load_array(args.index,m,"members")
    native=faiss.read_index(str(args.index.parent/m["files"]["faiss_index"]["path"]))
    faiss.omp_set_num_threads(1)
    metric=m['settings']['metric']
    if metric=='cosine':
        from .reference import exact_reference
        from .metrics import centroid_distances
        if not np.array_equal(np.sort(members),np.arange(len(x))):raise ValueError('Invalid membership coverage')
        answers,reference_scores=exact_reference(x,ids,queries[:args.queries],metric='cosine')
        records=[]
        for qi in range(args.queries):
            q=queries[qi]
            actual,scores=exact_topk(x[members],ids[members],q,metric='cosine')
            np.testing.assert_array_equal(actual,answers[qi]);np.testing.assert_array_equal(scores,reference_scores[qi])
            ds=centroid_distances(centroids,q,'cosine',np.diff(offsets))
            order=np.lexsort((np.arange(len(centroids)),ds));order=order[np.isfinite(ds[order])][:8]
            selected=np.concatenate([members[offsets[a]:offsets[a+1]] for a in order])
            partial,partial_scores=exact_topk(x[selected],ids[selected],q,metric='cosine')
            ref_ids,ref_scores=exact_reference(x[selected],ids[selected],q.reshape(1,-1),metric='cosine')
            np.testing.assert_array_equal(partial,ref_ids[0]);np.testing.assert_array_equal(partial_scores,ref_scores[0])
            records.append({'query_id':int(query_ids[qi]),'all_partition_match':True,'selected_partition_match':True,
                'probes':order.tolist(),'exact_ids':actual.tolist(),'exact_cosine_distances':scores.tolist()})
            print(f"query {int(query_ids[qi])}: cosine exhaustive and partition scans passed",flush=True)
        report={'index_id':m['artifact_id'],'prepared_id':p['artifact_id'],'metric':metric,
            'scope':'development cosine correctness sample; native float32 score order is not the canonical double-score contract',
            'oracle':'independent exhaustive guarded-BLAS reference versus sequential-coordinate partition scans',
            'queries':records,'machine_elapsed_seconds':time.perf_counter()-started}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
        print(args.output);return
    records=[]
    for qi in range(args.queries):
        q=queries[qi]
        expected, distances=exact_topk(x,ids,q)
        native.nprobe=native.nlist
        actual, actual_distances=native_topk_with_ties(native,q,ids)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_allclose(actual_distances,distances,rtol=1e-6,atol=1e-5)
        # Check native nearest-centroid selection against independent distances.
        delta=np.asarray(centroids,dtype=np.float64)-np.asarray(q,dtype=np.float64)
        centroid_distances=np.einsum("ij,ij->i",delta,delta)
        order=np.lexsort((np.arange(len(centroids)),centroid_distances))
        _, native_probes=native.quantizer.search(np.asarray(q).reshape(1,-1),8)
        np.testing.assert_array_equal(native_probes[0],order[:8])
        selected=np.concatenate([members[offsets[a]:offsets[a+1]] for a in order[:8]])
        selected_ids,selected_scores=exact_topk(x[selected],ids[selected],q)
        native.nprobe=8
        partial_ids,partial_scores=native_topk_with_ties(native,q,ids)
        np.testing.assert_array_equal(partial_ids,selected_ids)
        np.testing.assert_allclose(partial_scores,selected_scores,rtol=1e-6,atol=1e-5)
        records.append({"query_id":int(query_ids[qi]),"all_partition_match":True,
                        "eight_probe_match":True,"probes":order[:8].tolist(),
                        "exact_ids":expected.tolist(),"exact_squared_distances":distances.tolist()})
        print(f"query {int(query_ids[qi])}: all-partition and eight-probe checks passed",flush=True)
    report={"index_id":m["artifact_id"],"prepared_id":p["artifact_id"],
            "scope":"development correctness sample, not full ground truth or research result",
            "oracle":"chunked NumPy float64 squared-L2 exhaustive scan; ties by original ID",
            "queries":records,"machine_elapsed_seconds":time.perf_counter()-started}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f: json.dump(report,f,indent=2); f.write("\n")
    print(args.output)


if __name__=="__main__":
    main()
