"""Initial squared-L2 IVF_FLAT adapter; cache logic lives elsewhere."""
from dataclasses import dataclass
import hashlib
import faiss
import numpy as np
from .metrics import distances as profile_distances,centroid_distances,require_unit_rows


@dataclass
class IVFIndex:
    database: np.ndarray
    row_ids: np.ndarray
    native: object
    centroids: np.ndarray
    members: list
    payload_bytes: list
    build_settings: dict

    def probes(self, query, nprobes):
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.database.shape[1],) or not np.isfinite(query).all():
            raise ValueError("query must be a finite vector of the index dimension")
        if not 1 <= nprobes <= len(self.members):
            raise ValueError("nprobes must be within partition count")
        distances = centroid_distances(self.centroids,query,self.build_settings.get('metric','squared_l2'),[len(m) for m in self.members])
        if nprobes>np.isfinite(distances).sum():raise ValueError('Probe count exceeds eligible centroids')
        return np.lexsort((np.arange(len(self.members)), distances))[:nprobes]

    def search(self, query, nprobes, k):
        """Scan selected lists with deterministic original-ID tie handling.

        This reference scan makes the selected partitions explicit for tracing.
        Native Faiss still builds/assigns the index. It is not a runtime benchmark.
        """
        partitions = self.probes(query, nprobes)
        rows = np.concatenate([self.members[int(p)] for p in partitions])
        if k < 1:
            raise ValueError("k must be positive")
        scores = profile_distances(self.database[rows],query,self.build_settings.get('metric','squared_l2'))
        order = np.lexsort((self.row_ids[rows], scores))[:k]
        return self.row_ids[rows[order]], scores[order]


def build_index(database, row_ids, partitions, seed=0, learn=None, metric="squared_l2"):
    """Build once; native IDs are database row positions, original IDs stay separate."""
    x = np.array(database, dtype=np.float32, order="C", copy=True)
    ids = np.asarray(row_ids)
    training = x if learn is None else np.ascontiguousarray(learn, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("database must be a finite nonempty-dimensional matrix")
    if ids.shape != (len(x),) or ids.dtype.kind not in "iu" or np.any(ids < 0):
        raise ValueError("row IDs must be nonnegative integers, one per database row")
    if np.any(ids >= 2**63) or len(np.unique(ids)) != len(ids):
        raise ValueError("row IDs must be unique and below 2^63")
    if training.ndim != 2 or training.shape[1] != x.shape[1] or not np.isfinite(training).all():
        raise ValueError("learning matrix must match database dimensions and be finite")
    if not 1 <= partitions <= len(training):
        raise ValueError("partition count must fit learning sample")
    if metric not in ('squared_l2','cosine'):raise ValueError('Unsupported index metric')
    if metric=='cosine':require_unit_rows(x);require_unit_rows(training)
    faiss.omp_set_num_threads(1)
    quantizer=faiss.IndexFlatIP(x.shape[1]) if metric=='cosine' else faiss.IndexFlatL2(x.shape[1])
    native = faiss.IndexIVFFlat(quantizer, x.shape[1], partitions, faiss.METRIC_INNER_PRODUCT if metric=='cosine' else faiss.METRIC_L2)
    if metric=='cosine':native.cp.spherical=True
    native.cp.seed = seed
    native.cp.niter = 20
    native.cp.max_points_per_centroid = max(1, (len(training)+partitions-1)//partitions)
    native.train(training)
    centers = native.quantizer.reconstruct_n(0, partitions)
    zero_centroids=[]
    if metric=='cosine':
        norms=np.sqrt(np.sum(centers.astype(np.float64)**2,axis=1))
        valid=norms>0;zero_centroids=np.flatnonzero(~valid).tolist()
        if not valid.any():raise ValueError('No valid cosine centroids')
        centers[valid]=np.asarray(centers[valid].astype(np.float64)/norms[valid,None],dtype=np.float32)
        centers[~valid]=0
        native.quantizer.reset();native.quantizer.add(np.ascontiguousarray(centers))
        # Canonical assignment uses declared sequential cosine and partition-ID ties,
        # rather than relying on native float32 IP ties or zero-centroid behavior.
        center64=centers.astype(np.float64)
        for begin in range(0,len(x),8192):
            block=np.ascontiguousarray(x[begin:begin+8192]);dots=np.zeros((len(block),partitions),np.float64)
            for coordinate in range(x.shape[1]):dots+=block[:,coordinate,None].astype(np.float64)*center64[None,:,coordinate]
            scores=np.clip(1-dots,0,2);scores[:,~valid]=np.inf
            assignments=np.ascontiguousarray(np.argmin(scores,axis=1),dtype=np.int64)
            row_positions=np.arange(begin,begin+len(block),dtype=np.int64)
            native.add_core(len(block),faiss.swig_ptr(block),faiss.swig_ptr(row_positions),faiss.swig_ptr(assignments))
    else:native.add(x)
    members = []
    for p in range(partitions):
        size = native.invlists.list_size(p)
        if size:
            pointer = native.invlists.get_ids(p)
            try:
                rows = faiss.rev_swig_ptr(pointer, size).copy().astype(np.int64)
            finally:
                native.invlists.release_ids(p, pointer)
        else:
            rows = np.empty(0, dtype=np.int64)
        members.append(rows)
    payloads = [len(rows) * (4*x.shape[1]+8) for rows in members]
    return IVFIndex(x, ids.astype(np.uint64, copy=True), native, centers, members, payloads, {"metric":metric,"zero_norm_centroid_ids":zero_centroids,"empty_centroid_ids":[p for p,m in enumerate(members) if len(m)==0],"excluded_probe_partition_ids":sorted(set(zero_centroids)|{p for p,m in enumerate(members) if len(m)==0}) if metric=="cosine" else [],"centroid_normalization":"float64_norm_to_float32" if metric=="cosine" else "none","assignment":"sequential_float64_cosine_partition_id_ties" if metric=="cosine" else "native_faiss", "seed": seed, "iterations": 20, "threads": 1, "partitions": partitions, "learn_source": "database" if learn is None else "provided", "learn_rows": len(training), "learn_selection": "all_supplied_rows", "learn_values_sha256": hashlib.sha256(memoryview(training).cast("B")).hexdigest(), "max_points_per_centroid": native.cp.max_points_per_centroid})
