"""Offline query pools and exhaustive squared-L2 reference answers."""
import argparse
import json
import time
from pathlib import Path
import faiss
import numpy as np
from .artifacts import load_manifest, load_array, write_array, write_manifest


def write_query_pools(query_ids, counts, output, prepared_id):
    if len(counts)!=3 or sum(counts)!=len(query_ids) or min(counts)<=0:
        raise ValueError("Three positive split counts must cover the query pool")
    if len(np.unique(query_ids))!=len(query_ids):
        raise ValueError("Query IDs must be unique")
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    files={}; start=0
    for name,count in zip(["train","validation","test"],counts):
        files[name]=write_array(output,name,query_ids[start:start+count],"<u8")
        start+=count
    return write_manifest(output,"query_pools",files,
        {"order":"prepared_query_row_order", "counts":list(counts), "test_use":"sealed_until_final_evaluation"},
        {"prepared":prepared_id})[0]


def exact_reference(database, original_ids, queries, k=10, batch_size=64, progress=None, metric="squared_l2", chunk_rows=65536):
    if metric=='cosine':
        return cosine_reference(database,original_ids,queries,k,batch_size,chunk_rows,progress)
    if metric!='squared_l2':raise ValueError('Unsupported reference metric')
    if k<1 or len(database)<k:
        raise ValueError("Reference requires at least k database rows")
    faiss.omp_set_num_threads(1)
    flat=faiss.IndexFlatL2(database.shape[1])
    flat.add(np.ascontiguousarray(database,dtype=np.float32))
    answers=np.empty((len(queries),k),dtype=np.uint64)
    distances=np.empty((len(queries),k),dtype=np.float32)
    for start in range(0,len(queries),batch_size):
        q=np.ascontiguousarray(queries[start:start+batch_size],dtype=np.float32)
        scores,positions=flat.search(q,min(k+1,len(database)))
        for j in range(len(q)):
            ds=scores[j]; rows=positions[j]
            if len(ds)>k and ds[k-1]==ds[k]:
                radius=float(np.nextafter(ds[k-1],np.float32(np.inf)))
                _,ds,rows=flat.range_search(q[j:j+1],radius)
            ids=np.asarray(original_ids[rows],dtype=np.uint64)
            order=np.lexsort((ids,ds))[:k]
            answers[start+j]=ids[order]; distances[start+j]=ds[order]
        if progress is not None: progress(min(start+len(q),len(queries)),len(queries))
    return answers,distances



def cosine_reference(database,original_ids,queries,k=10,batch_size=32,chunk_rows=65536,progress=None):
    """Exhaustive blocks with a conservative double-dot boundary guard.

    BLAS evaluates EVERY corpus vector. For each block we retain all approximate
    scores <= kth + 2E, then evaluate retained rows with sequential binary64 dot.
    E = 4*gamma_(d+2)*max_row_norm*query_norm + 8*epsilon bounds differences between
    either double-dot reduction and exact real dot, including 1-dot and clipping.
    A discarded point cannot beat/tie the kth exact point: its lower bound exceeds
    upper bounds of at least k retained points. No candidate-count cap is applied.
    This assumes ordinary IEEE binary64 operations, no reduced-precision BLAS.
    """
    from .metrics import distances,require_unit_rows
    from threadpoolctl import threadpool_limits
    if k<1 or len(database)<k or batch_size<1 or chunk_rows<1:raise ValueError('Invalid reference size')
    database=np.asarray(database,dtype=np.float32);queries=np.asarray(queries,dtype=np.float32)
    require_unit_rows(database);require_unit_rows(queries)
    ids=np.asarray(original_ids,dtype=np.uint64)
    if len(ids)!=len(database) or len(np.unique(ids))!=len(ids):raise ValueError('Reference IDs must be unique')
    dim=database.shape[1];eps=np.finfo(np.float64).eps
    if (dim+2)*eps>=.5:raise ValueError('Dimension exceeds verified rounding-bound range')
    gamma=(dim+2)*eps/(1-(dim+2)*eps)
    answers=np.empty((len(queries),k),dtype=np.uint64);scores=np.empty((len(queries),k),dtype=np.float64)
    with threadpool_limits(limits=1,user_api='blas'):
        for start in range(0,len(queries),batch_size):
            q=np.asarray(queries[start:start+batch_size],dtype=np.float64)
            qnorm=np.sqrt(np.sum(q*q,axis=1))
            best_ids=[np.empty(0,dtype=np.uint64) for _ in q]
            best_scores=[np.empty(0,dtype=np.float64) for _ in q]
            for begin in range(0,len(database),chunk_rows):
                block=np.asarray(database[begin:begin+chunk_rows],dtype=np.float64)
                approx=np.clip(1-block@q.T,0,2)
                maxnorm=np.sqrt(np.max(np.sum(block*block,axis=1)))
                bound=4*gamma*maxnorm*qnorm+8*eps
                take=min(k,len(block));local_ids=ids[begin:begin+len(block)]
                for j in range(len(q)):
                    threshold=np.partition(approx[:,j],take-1)[take-1]
                    candidate=np.flatnonzero(approx[:,j]<=threshold+2*bound[j])
                    exact=distances(block[candidate],q[j],'cosine')
                    local_order=np.lexsort((local_ids[candidate],exact))[:take]
                    keep=candidate[local_order];exact=exact[local_order]
                    combined_ids=np.concatenate((best_ids[j],local_ids[keep]))
                    combined_scores=np.concatenate((best_scores[j],exact))
                    order=np.lexsort((combined_ids,combined_scores))[:k]
                    best_ids[j]=combined_ids[order];best_scores[j]=combined_scores[order]
            for j in range(len(q)):answers[start+j]=best_ids[j];scores[start+j]=best_scores[j]
            if progress is not None:progress(start+len(q),len(queries))
    return answers,scores

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prepared",type=Path,required=True)
    p.add_argument("--pools-output",type=Path,required=True)
    p.add_argument("--reference-output",type=Path,required=True)
    p.add_argument("--split-counts",type=int,nargs=3,default=[6000,2000,2000])
    p.add_argument("--reference-splits",nargs="+",choices=["train","validation"],default=["train","validation"])
    args=p.parse_args(); started=time.perf_counter()
    m=load_manifest(args.prepared)
    metric=m["settings"]["metric"]
    if metric not in ("squared_l2","cosine"):raise ValueError("Unsupported reference metric")
    qids=load_array(args.prepared,m,"query_ids")
    pool_path=write_query_pools(qids,args.split_counts,args.pools_output,m["artifact_id"])
    pool=load_manifest(pool_path)
    x=load_array(args.prepared,m,"database"); ids=load_array(args.prepared,m,"database_ids")
    query_array=load_array(args.prepared,m,"queries")
    selected_positions=[];offset=0
    for name,count in zip(['train','validation','test'],args.split_counts):
        if name in args.reference_splits:selected_positions.extend(range(offset,offset+count))
        offset+=count
    selected_positions=np.asarray(selected_positions,dtype=np.int64)
    development_count=len(selected_positions)
    last=[0.0]
    def progress(done,total):
        now=time.perf_counter()
        if now-last[0]>20 or done==total:
            print(f"exact reference: {done}/{total} development queries",flush=True);last[0]=now
    answers,distances=exact_reference(x,ids,query_array[selected_positions],progress=progress,metric=metric)
    args.reference_output.mkdir(parents=True,exist_ok=False)
    files={"query_ids":write_array(args.reference_output,"query_ids",qids[selected_positions],"<u8"),
           "neighbor_ids":write_array(args.reference_output,"neighbor_ids",answers,"<u8"),
           ("squared_distances" if metric=="squared_l2" else "cosine_distances"):write_array(args.reference_output,"squared_distances" if metric=="squared_l2" else "cosine_distances",distances,"<f4" if metric=="squared_l2" else "<f8")}
    output,_=write_manifest(args.reference_output,"exact_reference",files,
        {"metric":metric, "k":10, "method":"Faiss IndexFlatL2 exhaustive" if metric=="squared_l2" else "exhaustive_float64_BLAS_blocks_guarded_sequential_boundary_rerank", "ties":"original_row_id",
         "cosine_error_bound":"4*gamma_(d+2)*max_block_norm*query_norm+8*binary64_epsilon; retain all <= kth+2*bound; no candidate cap" if metric=="cosine" else None,
         "threads":1, "offline_batch_size":64, "splits":args.reference_splits, "final_test_computed":False},
        {"prepared":m["artifact_id"],"query_pools":pool["artifact_id"]})
    report={"reference_manifest":str(output),"pool_manifest":str(pool_path),
            "development_queries":development_count,"test_queries_uncomputed":args.split_counts[2],
            "machine_elapsed_seconds":time.perf_counter()-started}
    (args.reference_output/"reference-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
