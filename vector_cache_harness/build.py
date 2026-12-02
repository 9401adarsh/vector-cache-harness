"""Build a fixed squared-L2 IVF index from a prepared manifest."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .artifacts import load_manifest, load_array, export_index
from .index import build_index


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--partitions", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learning-source", choices=["learn", "database"], default="learn")
    p.add_argument("--learning-rows",type=int)
    args = p.parse_args()
    start = time.perf_counter()
    manifest = load_manifest(args.prepared)
    if manifest["kind"] != "prepared" or manifest["settings"]["metric"] not in ("squared_l2","cosine"):
        raise ValueError("Unsupported prepared metric")
    x = load_array(args.prepared,manifest,"database")
    ids = load_array(args.prepared,manifest,"database_ids")
    learn = load_array(args.prepared,manifest,args.learning_source)
    selection=np.arange(len(learn),dtype=np.int64)
    if args.learning_rows is not None:
        if args.learning_rows<1:raise ValueError('Learning row count must be positive')
        selection=np.sort(np.random.default_rng(args.seed).choice(len(learn),min(args.learning_rows,len(learn)),replace=False))
        learn=np.asarray(learn[selection],dtype=np.float32)
    index = build_index(x,ids,partitions=args.partitions,seed=args.seed,
                        learn=learn if args.learning_source=='learn' or args.learning_rows is not None else None,
                        metric=manifest['settings']['metric'])
    import hashlib
    learning_ids=load_array(args.prepared,manifest,'learn_ids' if args.learning_source=='learn' else 'database_ids')[selection]
    index.build_settings['learning_original_ids_sha256']=hashlib.sha256(np.ascontiguousarray(learning_ids,dtype='<u8').tobytes()).hexdigest()
    index.build_settings['learning_selection_seed']=args.seed
    index.build_settings['learn_selection']='seeded_without_replacement_sorted_positions' if args.learning_rows is not None else 'all_supplied_rows' 
    index.build_settings["learning_role"] = args.learning_source
    index.build_settings["learning_parent_id"] = manifest["artifact_id"]
    members = np.concatenate(index.members)
    if not np.array_equal(np.sort(members),np.arange(len(x))):
        raise RuntimeError("Index membership is not a database permutation")
    output = export_index(index,args.output,prepared_manifest=args.prepared)
    np.ascontiguousarray(learning_ids,dtype='<u8').tofile(args.output/'learning-original-ids.bin')
    counts = [len(rows) for rows in index.members]
    report = {"index_manifest": str(output), "database_rows":len(x), "learning_rows":len(learn),
              "partitions":len(counts), "empty_partitions":counts.count(0),
              "min_partition_rows":min(counts), "max_partition_rows":max(counts),
              "total_payload_bytes":sum(index.payload_bytes),
              "membership_check":"every database row exactly once",
              "machine_elapsed_seconds":time.perf_counter()-start}
    (args.output/"build-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
