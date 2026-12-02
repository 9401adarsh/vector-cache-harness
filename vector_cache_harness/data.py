"""Source-format adapters producing common dense-vector artifacts."""
import argparse
import json
from pathlib import Path
import numpy as np
from .artifacts import digest, file_entry, write_manifest

ID_ROLES = {"database": "database_ids", "queries": "query_ids", "learn": "learn_ids"}


def read_fvecs(path):
    path = Path(path)
    with path.open("rb") as f:
        prefix = f.read(4)
    if len(prefix) != 4:
        raise ValueError(f"Missing dimension header: {path}")
    dim = int.from_bytes(prefix, "little", signed=True)
    if dim <= 0 or path.stat().st_size % ((dim + 1) * 4):
        raise ValueError(f"Invalid fvecs shape: {path}")
    rows = path.stat().st_size // ((dim + 1) * 4)
    words = np.memmap(path, dtype="<i4", mode="r", shape=(rows, dim+1))
    for start in range(0, rows, 10000):
        block = words[start:start+10000]
        if not np.all(block[:,0] == dim):
            raise ValueError(f"Inconsistent dimensions near row {start}: {path}")
        finite = np.isfinite(block[:,1:].view("<f4")).all(axis=1)
        if not finite.all():
            bad = (np.flatnonzero(~finite) + start).tolist()
            raise ValueError(f"Nonfinite values at original IDs {bad}: {path}")
    return words[:,1:].view("<f4")


def prepare_fvecs(sources, output, source_identity):
    """Stream unnormalized fvecs roles to the shared little-endian layout."""
    if not {"database", "queries"} <= sources.keys() or sources.keys() - ID_ROLES.keys():
        raise ValueError("Expected database, queries, and optional learn roles")
    arrays = {role: read_fvecs(path) for role,path in sources.items()}
    if len({a.shape[1] for a in arrays.values()}) != 1:
        raise ValueError("Source roles have different dimensions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files, provenance = {}, {}
    for role, array in arrays.items():
        target = output / (role + ".bin")
        id_role = ID_ROLES[role]
        id_path = output / (id_role + ".bin")
        with target.open("xb") as dst, id_path.open("xb") as ids:
            for start in range(0, len(array), 10000):
                stop = min(start+10000, len(array))
                np.ascontiguousarray(array[start:stop],dtype="<f4").tofile(dst)
                np.arange(start,stop,dtype="<u8").tofile(ids)
        files[role] = file_entry(target) | {"dtype": "<f4", "shape": list(array.shape)}
        files[id_role] = file_entry(id_path) | {"dtype": "<u8", "shape": [len(array)]}
        source = Path(sources[role])
        provenance[role] = {"filename": source.name, "bytes": source.stat().st_size,
                            "sha256": digest(source), "shape": list(array.shape)}
    return write_manifest(output, "prepared", files,
        {"metric": "squared_l2", "preprocessing": "none", "source_identity": source_identity,
         "sources": provenance, "original_ids": "zero_based_source_row_number"}, {})[0]


def prepare_sift(source, output):
    source = Path(source)
    sources = {"database": source/"sift_base.fvecs", "queries": source/"sift_query.fvecs",
               "learn": source/"sift_learn.fvecs"}
    expected = {"database": (1000000,128), "queries": (10000,128), "learn": (100000,128)}
    acquisition_path = source.parent / "sift-acquisition.json"
    acquisition = json.loads(acquisition_path.read_text())
    for role,path in sources.items():
        if read_fvecs(path).shape != expected[role]:
            raise ValueError(f"Unexpected SIFT shape for {role}")
        if digest(path) != acquisition["files"][path.name]["sha256"]:
            raise ValueError(f"Source differs from acquisition record: {path.name}")
    identity = {"dataset_id": "sift1m-texmex", "source_url": acquisition["source"],
                "fallback_used": acquisition["fallback_used"], "archive_sha256": acquisition["archive"]["sha256"],
                "acquisition_record_sha256": digest(acquisition_path)}
    return prepare_fvecs(sources, output, identity)



def prepare_glove(source,output,verify_benchmark_shape=True):
    """Prepare only the declared ANN-Benchmarks GloVe-100 angular input."""
    import h5py
    from .metrics import normalize_rows
    source=Path(source);output=Path(output)
    if source.name!='glove-100-angular.hdf5':raise ValueError('Expected explicit GloVe-100 angular filename')
    arrays={};excluded={};shapes={}
    with h5py.File(source,'r') as f:
        metric=f.attrs.get('distance')
        if isinstance(metric,bytes):metric=metric.decode()
        if metric!='angular':raise ValueError('Expected angular benchmark attribute')
        for role,key,shape in [('database','train',(1183514,100)),('queries','test',(10000,100))]:
            values=np.asarray(f[key],dtype=np.float32)
            if verify_benchmark_shape and values.shape!=shape:raise ValueError('Unexpected GloVe benchmark shape')
            if not np.isfinite(values).all():raise ValueError('Nonfinite GloVe source values: '+key)
            normalized,retained,zeros=normalize_rows(values)
            arrays[role]=(normalized,retained.astype(np.uint64))
            excluded[role]={'source_role':key,'zero_norm_original_ids':zeros.tolist(),'reason':'zero_norm',
                            'source_rows':len(values),'retained_rows':len(retained)}
            shapes[key]=list(values.shape)
    if arrays['database'][0].shape[1]!=arrays['queries'][0].shape[1]:raise ValueError('GloVe role dimensions differ')
    output.mkdir(parents=True,exist_ok=False);files={}
    from .artifacts import write_array
    for role,(vectors,ids) in arrays.items():
        files[role]=write_array(output,role,vectors,'<f4')
        files[ID_ROLES[role]]=write_array(output,ID_ROLES[role],ids,'<u8')
    ep=output/'exclusions.json';ep.write_text(json.dumps(excluded,indent=2)+'\n');files['exclusions']=file_entry(ep)
    return write_manifest(output,'prepared',files,
        {'metric':'cosine','preprocessing':'float64_norm_then_unit_float32;zero_exclusion',
         'distance_convention':'clamp(1-sequential_float64_dot_of_stored_float32,0,2)',
         'source_identity':{'dataset_id':'glove-100-angular-ann-benchmarks','source_url':'https://ann-benchmarks.com/glove-100-angular.hdf5',
                            'source_sha256':digest(source),'source_bytes':source.stat().st_size,'source_metric':'angular','source_shapes':shapes},
         'original_ids':'zero_based_source_row_number','source_roles':{'database':'train','queries':'test'},
         'exclusion_manifest':'exclusions.json'}, {})[0]


def main():
    parser = argparse.ArgumentParser(description='Prepare the declared dataset into common vectors/IDs')
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',choices=['sift','glove100'],default='sift')
    args=parser.parse_args()
    print((prepare_sift if args.dataset=='sift' else prepare_glove)(args.source,args.output))


if __name__=='__main__':main()
