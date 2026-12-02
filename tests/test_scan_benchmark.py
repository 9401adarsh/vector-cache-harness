"""Real artifact interoperability and work accounting; no performance thresholds."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest
from vector_cache_harness.artifacts import export_index, write_array, write_manifest
from vector_cache_harness.index import build_index


def test_training_only_scan_benchmark(tmp_path):
    database = (np.arange(240, dtype=np.float32).reshape(80, 3)-41)/7
    queries = np.array([[1, 2, 3], [100, 20, -7], [-3, 0, 5], [9, 8, 7]], dtype=np.float32)
    ids = np.array([900, 3, 77, 15], dtype=np.uint64)
    prepared = tmp_path/'prepared'
    prepared.mkdir()
    files = {name: write_array(prepared, name, value, dtype) for name, value, dtype in [
        ('database', database, '<f4'), ('database_ids', np.arange(1000,1080,dtype=np.uint64), '<u8'),
        ('queries', queries, '<f4'), ('query_ids', ids, '<u8')]}
    ppath, pid = write_manifest(prepared, 'prepared', files, {'metric':'squared_l2','preprocessing':'none'}, {})
    index = build_index(database, np.arange(1000,1080,dtype=np.uint64), partitions=2, seed=7)
    ipath = export_index(index, tmp_path/'indexed', prepared_manifest=ppath)
    pools = tmp_path/'pools'
    pools.mkdir()
    poolfiles = {role:write_array(pools,role,values,'<u8') for role,values in
                 [('train',[77,900]),('validation',[3]),('test',[15])]}
    qpath, qid = write_manifest(pools,'query_pools',poolfiles,{}, {'prepared':pid})
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'query_count':2,'max_vectors':17,'repetitions':3,'warmup_repetitions':1}))
    out = tmp_path/'result'
    binary = Path(__file__).resolve().parents[1]/'build'/'harness-scan-benchmark'
    subprocess.run([str(binary),'--index',str(ipath),'--query-pools',str(qpath),
                    '--config',str(config),'--output',str(out)],check=True,capture_output=True,text=True)
    result = json.loads((out/'scan-benchmark.json').read_text())
    producer = result['producer']
    assert producer['binary_sha256'] == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert producer['compiler'] and producer['build_type']
    assert producer['system'] == platform.system()
    assert producer['release'] == platform.release()
    assert producer['machine'] == platform.machine()
    assert producer['cpu_model'] and producer['cpu_model'] != 'unavailable'
    assert producer['cmake_cache_sha256'] == hashlib.sha256((binary.parent/'CMakeCache.txt').read_bytes()).hexdigest()
    assert (out/'config.json').read_bytes() == config.read_bytes()
    assert result['scope'] == 'resident_scan_microbenchmark_not_search_latency'
    assert result['metric'] == 'squared_l2' and result['dimension'] == 3
    assert result['threads'] == 1
    assert result['prepared_id'] == pid and result['query_pools_id'] == qid
    assert result['index_id'] == json.loads(ipath.read_text())['artifact_id']
    assert result['config_sha256'] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert result['training_query_ids'] == [77,900]
    assert result['database_selection'] == 'first_rows_original_order'
    assert result['sampled_vectors'] == 17 and result['query_count'] == 2
    assert result['distances_per_repetition'] == 34
    assert result['repetitions'] == 3 and result['warmup_repetitions'] == 1
    checksum = 0.0
    for query in queries[[2,0]]:
        for vector in database[:17]:
            distance = np.float32(0)
            for a,b in zip(query,vector):
                diff = np.float32(a-b)
                distance = np.float32(distance+np.float32(diff*diff))
            checksum += float(distance)
    assert result['checksum'] == pytest.approx(checksum,rel=2e-7)
    assert len(result['samples']) == 3
    for sample in result['samples']:
        assert sample['cpu_ns'] >= 0 and sample['wall_ns'] >= 0
        assert sample['cpu_ns_per_vector'] == pytest.approx(sample['cpu_ns']/34)
        assert sample['wall_ns_per_vector'] == pytest.approx(sample['wall_ns']/34)
    for clock in ['cpu','wall']:
        assert result[f'median_{clock}_ns_per_vector'] == pytest.approx(
            np.median([s[f'{clock}_ns_per_vector'] for s in result['samples']]))
