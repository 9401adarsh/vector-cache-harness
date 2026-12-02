"""Export only trusted, frozen local diagnostic trees; never fit or retune models."""
import argparse
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .artifacts import digest, load_manifest
from .feature_reference import FEATURE_NAMES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export_model(model, feature_names, provenance):
    """Numeric binary trees; sklearn leaf values already include learning rate."""
    require(isinstance(model, HistGradientBoostingClassifier), 'Expected histogram boosting classifier')
    require(np.array_equal(model.classes_, [0, 1]), 'Only binary classes [0,1] are supported')
    count = len(feature_names)
    require(count in (8, 15) and feature_names == FEATURE_NAMES[:count], 'Noncanonical feature order')
    require(model.n_features_in_ == count, 'Model feature count differs')
    require(not np.any(model.is_categorical_), 'Categorical features are unsupported')
    baseline = np.asarray(model._baseline_prediction)
    require(baseline.size == 1 and np.isfinite(baseline).all(), 'Invalid binary baseline')
    trees = []
    for iteration in model._predictors:
        require(len(iteration) == 1, 'Multiclass tree layout is unsupported')
        nodes = []
        for source in iteration[0].nodes:
            require(not source['is_categorical'], 'Categorical split is unsupported')
            node = dict(value=float(source['value']), feature_idx=int(source['feature_idx']),
                        num_threshold=float(source['num_threshold']), left=int(source['left']),
                        right=int(source['right']), is_leaf=bool(source['is_leaf']))
            require(math.isfinite(node['value']) and math.isfinite(node['num_threshold']), 'Nonfinite tree node')
            if not node['is_leaf']:
                require(0 <= node['feature_idx'] < count, 'Tree split feature outside model')
            nodes.append(node)
        require(nodes, 'Empty tree')
        visited, pending = set(), [0]
        while pending:
            index = pending.pop()
            require(0 <= index < len(nodes) and index not in visited, 'Invalid tree topology')
            visited.add(index)
            if not nodes[index]['is_leaf']:
                pending.extend([nodes[index]['left'], nodes[index]['right']])
        require(len(visited) == len(nodes), 'Unreachable tree node')
        trees.append(dict(nodes=nodes))
    require(trees, 'Model has no trees')
    return dict(schema_version=1, model_family='hist_gradient_boosting', feature_schema='h1_features_v1',
                feature_names=list(feature_names), transforms=['already_applied']*count,
                baseline_logit=float(baseline.reshape(-1)[0]), trees=trees,
                training_provenance=dict(provenance))


def _predict_tree(tree, X):
    """Independent numeric traversal over exported node records."""
    nodes = tree['nodes']
    leaf = np.array([n['is_leaf'] for n in nodes], dtype=bool)
    feature = np.array([n['feature_idx'] for n in nodes], dtype=np.int64)
    threshold = np.array([n['num_threshold'] for n in nodes])
    left = np.array([n['left'] for n in nodes], dtype=np.int64)
    right = np.array([n['right'] for n in nodes], dtype=np.int64)
    value = np.array([n['value'] for n in nodes])
    positions = np.zeros(len(X), dtype=np.int64)
    for _ in range(len(nodes)):
        active = np.flatnonzero(~leaf[positions])
        if not len(active):
            return value[positions]
        current = positions[active]
        go_left = X[active,feature[current]] <= threshold[current]
        positions[active] = np.where(go_left,left[current],right[current])
    raise ValueError('Tree traversal did not terminate')


def predict_exported(artifact, X):
    X = np.asarray(X,dtype=np.float64)
    require(X.ndim == 2 and X.shape[1] == len(artifact['feature_names']) and np.isfinite(X).all(),
            'Expected finite model feature matrix')
    logits = np.full(len(X),artifact['baseline_logit'])
    for tree in artifact['trees']:
        logits += _predict_tree(tree,X)
    require(np.isfinite(logits).all(), 'Nonfinite exported logit')
    positive = logits >= 0
    probability = np.empty(len(X))
    probability[positive] = 1/(1+np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    probability[~positive] = exponent/(1+exponent)
    return probability


def _threshold_probes(tree, count):
    """Reach each internal node subject to ancestors, at threshold and nextafter."""
    nodes = tree['nodes']
    pending = [(0,np.full(count,-np.inf),np.full(count,np.inf))]
    probes = []
    while pending:
        index,lower,upper = pending.pop()
        node = nodes[index]
        if node['is_leaf']:
            continue
        feature,threshold = node['feature_idx'],node['num_threshold']
        row = np.zeros(count)
        for column in range(count):
            if row[column] <= lower[column]:
                row[column] = np.nextafter(lower[column],np.inf)
            if row[column] > upper[column]:
                row[column] = upper[column]
        for target,child in [(threshold,node['left']),(np.nextafter(threshold,np.inf),node['right'])]:
            probe = row.copy()
            probe[feature] = target
            require(np.isfinite(probe).all() and np.all(probe>lower) and np.all(probe<=upper),
                    'Cannot reach threshold probe within ancestor constraints')
            cursor = 0
            while cursor != index and not nodes[cursor]['is_leaf']:
                current = nodes[cursor]
                cursor = current['left'] if probe[current['feature_idx']] <= current['num_threshold'] else current['right']
            require(cursor == index, 'Threshold probe misses intended split')
            actual = node['left'] if probe[feature] <= threshold else node['right']
            require(actual == child, 'Threshold equality/nextafter branch mismatch')
            probes.append(probe)
        left_upper = upper.copy(); left_upper[feature] = min(left_upper[feature],threshold)
        right_lower = lower.copy(); right_lower[feature] = max(right_lower[feature],threshold)
        pending.append((node['left'],lower.copy(),left_upper))
        pending.append((node['right'],right_lower,upper.copy()))
    return np.asarray(probes,dtype=np.float64).reshape(-1,count)


def verify_export(model, artifact, X):
    """Compare all source probabilities and every tree's threshold paths to sklearn."""
    with threadpool_limits(limits=1):
        expected = model.predict_proba(X)[:,1]
        actual = predict_exported(artifact,X)
        error = float(np.max(np.abs(actual-expected),initial=0))
        require(error <= 1e-9, 'Exported source probabilities differ from sklearn')
        boundary_error,probe_count = 0.0,0
        count = len(artifact['feature_names'])
        for tree,iteration in zip(artifact['trees'],model._predictors):
            probes = _threshold_probes(tree,count)
            if not len(probes):
                continue
            reference = iteration[0].predict(probes,np.empty((0,8),dtype=np.uint32),
                                            np.zeros(count,dtype=np.uint32),n_threads=1)
            observed = _predict_tree(tree,probes)
            difference = float(np.max(np.abs(reference-observed),initial=0))
            require(difference <= 1e-9, 'Threshold tree predictions differ from sklearn')
            boundary_error = max(boundary_error,difference)
            probe_count += len(probes)
    return dict(rows=len(X),source_max_abs_error=error,threshold_probes=probe_count,
                threshold_max_abs_error=boundary_error,tolerance=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('comparison','features','feature-config','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    comparison_path = args.comparison.resolve()
    trusted_root = root/'results/boosted-tree-diagnostic-verified'
    relative = comparison_path.relative_to(trusted_root)
    require(relative.parts in [('seed0','nearby_distinct','comparison.json'),
                               ('seed1','nearby_distinct','comparison.json')], 'Only frozen nearby seed0/1 models are authorized')
    require(not args.output.exists(), 'Output directory must be new')
    comparison = json.loads(comparison_path.read_text())
    source_provenance_path = trusted_root/'provenance.json'
    source_provenance = json.loads(source_provenance_path.read_text())
    require(source_provenance['sklearn_version'] == sklearn.__version__, 'Use the recorded sklearn environment')
    recorded = source_provenance['input_and_source_sha256']
    frozen = {}
    def freeze(path, original=False):
        path = Path(path).resolve()
        value = digest(path)
        if original:
            require(recorded.get(str(path)) == value, 'Input changed since frozen tree fitting: '+str(path))
        frozen[str(path)] = value
        return value
    freeze(comparison_path); freeze(source_provenance_path)
    freeze(args.features,original=True)
    feature_manifest = load_manifest(args.features)
    require(feature_manifest['kind']=='causal_features' and feature_manifest['settings']['feature_schema']=='h1_features_v1', 'Wrong feature artifact kind/schema')
    require(feature_manifest['settings']['feature_names']==FEATURE_NAMES, 'Wrong feature order')
    require(comparison['family']=='nearby_distinct' and comparison['seed']==int(relative.parts[0][-1]), 'Comparison family/seed mismatch')
    for key,parent in [('index_id','index'),('trace_id','trace')]:
        require(comparison[key]==feature_manifest['parents'][parent], 'Comparison feature parent mismatch')
    require(comparison['feature_id']==feature_manifest['artifact_id'], 'Comparison feature identity mismatch')
    config_hash = freeze(args.feature_config)
    feature_config = json.loads(args.feature_config.read_text())
    require(feature_config==feature_manifest['settings']['config'], 'Feature configuration differs from fitted data')
    label_manifest_path = args.features.parent.parent/'manifest.json'
    freeze(label_manifest_path,original=True)
    labels = load_manifest(label_manifest_path)
    require(labels['artifact_id']==comparison['label_id'] and labels['settings']['feature_id']==feature_manifest['artifact_id'], 'Label provenance mismatch')
    csv_path = args.features.parent/feature_manifest['files']['features']['path']
    freeze(csv_path,original=True)
    with csv_path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    require(rows and {row['split'] for row in rows}=={'train','validation'}, 'Expected train/validation rows only')
    X = np.array([[float(row[name]) for name in FEATURE_NAMES] for row in rows])
    require(np.isfinite(X).all(), 'Nonfinite source features')
    exports,reports = {},{}
    for name,count in [('history',8),('history_ivf',15)]:
        # The original logistic artifact anchors the exact feature-config hash used by fitting.
        original_path = args.features.parent.parent/(name+'-model.json')
        freeze(original_path,original=True)
        original = json.loads(original_path.read_text())['training_provenance']
        require(original['feature_config_sha256']==config_hash and original['feature_id']==feature_manifest['artifact_id'], 'Original feature config hash mismatch')
        selected = comparison['models'][name]
        require(selected['feature_names']==FEATURE_NAMES[:count], 'Selected model feature names differ')
        model_path = Path(selected['model_path'])
        if not model_path.is_absolute():
            model_path = root/model_path
        model_path = model_path.resolve()
        require(model_path==comparison_path.parent/(name+'-trees.joblib'), 'Untrusted model path')
        model_hash = freeze(model_path)
        require(model_hash==selected['model_sha256'], 'Frozen joblib hash differs')
        # Only verified repository-local joblib artifacts are deserialized.
        model = joblib.load(model_path)
        provenance = dict(index_id=comparison['index_id'],trace_id=comparison['trace_id'],
            feature_config_sha256=config_hash,family=comparison['family'],seed=comparison['seed'],
            feature_id=comparison['feature_id'],label_id=comparison['label_id'],
            source_joblib_sha256=model_hash,sklearn_version=sklearn.__version__)
        artifact = export_model(model,FEATURE_NAMES[:count],provenance)
        reports[name] = verify_export(model,artifact,np.ascontiguousarray(X[:,:count]))
        exports[name] = artifact
    for path,expected in frozen.items():
        require(digest(path)==expected, 'Input changed during tree export: '+path)
    args.output.mkdir(parents=True)
    for name,artifact in exports.items():
        (args.output/(name+'-trees.json')).write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')
    report = dict(status='complete',scope='frozen_nearby_tree_export_no_retraining',models=reports,
                  input_and_source_sha256=frozen,sklearn_version=sklearn.__version__,
                  exporter_sha256=digest(Path(__file__)),final_test_used=False)
    (args.output/'export-report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['models'],sort_keys=True))


if __name__ == '__main__':
    main()
