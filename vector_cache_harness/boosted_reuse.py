"""Bounded prediction-only tree diagnostic on frozen H1 feature artifacts."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import joblib,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from scipy.special import expit
from threadpoolctl import threadpool_limits
from .artifacts import digest,load_manifest
from .capacity_check import require,save_json,FAMILIES
from .train_reuse import prediction_metrics
from .feature_reference import FEATURE_NAMES

KEYS=('query_event_id','partition_id','split','split_query_index')
SETTINGS=dict(learning_rate=.05,min_samples_leaf=20,l2_regularization=1.,max_bins=255,
              max_leaf_nodes=31,early_stopping=False,random_state=0,categorical_features=None,
              class_weight=None)

def read_csv(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('seed0','seed1','traces0','traces1','output'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args();require(not a.output.exists(),'Output must be new');a.output.mkdir(parents=True)
 started=time.perf_counter();frozen={};sources=[a.seed0,a.seed1];trace_roots=[a.traces0,a.traces1]
 require(a.seed0.resolve()!=a.seed1.resolve(),'Distinct seed inputs required')
 traces={}
 for seed,tr in enumerate(trace_roots):
  for family in FAMILIES:
   tp=tr/family/'manifest.json';tm=load_manifest(tp)
   require(tm['settings']['seed']==seed and tm['settings']['family']==family,'Wrong workload seed/family')
   traces[seed,family]=tm
   for path in [tp]+[tp.parent/e['path'] for e in tm['files'].values()]:frozen[str(path.resolve())]=digest(path)
 require(len({tm['parents']['index'] for tm in traces.values()})==1,'Index differs across comparison')
 for source in sources:
  for family in FAMILIES:
   d=source/family
   paths=[d/'manifest.json',d/'labels.csv',d/'features/manifest.json',d/'features/features.csv',d/'prediction-report.json']
   for name in ('history','history_ivf'):paths += [d/(name+'-model.json'),d/(name+'-scores')/'scores.json',d/(name+'-scores')/'predictions.csv']
   for path in paths:frozen[str(path.resolve())]=digest(path)
 root=Path(__file__).resolve().parents[1]
 for path in list((root/'vector_cache_harness').glob('*.py'))+[root/'requirements-lock.txt']:
  frozen[str(path.resolve())]=digest(path)
 cfg=dict(estimator='HistGradientBoostingClassifier',fixed=SETTINGS,depth_grid=[2,3],rounds_grid=[50,100],
          selection='validation_AP_exact_ties_shallower_then_fewer_rounds',threads=1,scaling='none',
          fit_split='train',selection_split='validation',validation_refit=False,final_test_used=False)
 save_json(a.output/'config.json',cfg)
 save_json(a.output/'provenance.json',dict(input_and_source_sha256=frozen,sklearn_version=sklearn.__version__,numpy_version=np.__version__,joblib_version=joblib.__version__))
 results=[]
 with threadpool_limits(limits=1):
  for seed,source in enumerate(sources):
   for family in FAMILIES:
    d=source/family;out=a.output/f'seed{seed}'/family;out.mkdir(parents=True)
    fm=load_manifest(d/'features/manifest.json');lm=load_manifest(d/'manifest.json')
    require(lm['settings']['feature_id']==fm['artifact_id'] and lm['parents']['trace']==fm['parents']['trace'],'Feature/label identity mismatch')
    require(fm['parents']['trace']==traces[seed,family]['artifact_id'],'Feature/workload identity mismatch')
    require(lm['settings']['horizon_queries']==100,'Expected fixed100-query horizon')
    features=read_csv(d/'features/features.csv');labels=read_csv(d/'labels.csv')
    require(len(features)==len(labels),'Row count mismatch')
    require(all(all(f[k]==l[k] for k in KEYS) for f,l in zip(features,labels)),'Row identity mismatch')
    names=fm['settings']['feature_names'];require(names==FEATURE_NAMES,'Expected canonical ordered features')
    X=np.array([[float(r[n]) for n in names] for r in features]);y=np.array([int(r['reuse_label']) if r['reuse_label'] else -1 for r in labels])
    splits=np.array([r['split'] for r in features]);require(set(splits)=={'train','validation'},'No test inputs allowed')
    train=(splits=='train')&(y>=0);val=(splits=='validation')&(y>=0)
    require(np.isfinite(X).all() and set(y[train])=={0,1} and set(y[val])=={0,1},'Need finite inputs and both classes')
    old=json.loads((d/'prediction-report.json').read_text());require(old['feature_id']==fm['artifact_id'] and old['label_id']==lm['artifact_id'],'Baseline identity mismatch')
    record=dict(seed=seed,family=family,trace_id=fm['parents']['trace'],index_id=fm['parents']['index'],feature_id=fm['artifact_id'],label_id=lm['artifact_id'],training_examples=int(train.sum()),validation_examples=int(val.sum()),validation_prevalence=float(y[val].mean()),models={})
    for name,ncols in [('history',8),('history_ivf',15)]:
     mp=d/(name+'-model.json');linear=json.loads(mp.read_text());pr=linear['training_provenance']
     require(linear['feature_names']==names[:ncols],'Logistic feature order mismatch')
     require(pr['feature_id']==fm['artifact_id'] and pr['label_id']==lm['artifact_id'] and pr['index_id']==fm['parents']['index'],'Wrong logistic model provenance')
     saved=read_csv(d/(name+'-scores')/'predictions.csv');sm=json.loads((d/(name+'-scores')/'scores.json').read_text())
     require(sm['features_sha256']==digest(d/'features/features.csv') and sm['model_sha256']==digest(mp),'Logistic score provenance mismatch')
     require(len(saved)==len(features) and all(all(f[k]==r[k] for k in KEYS) for f,r in zip(features,saved)),'Logistic score alignment mismatch')
     linear_p=np.array([float(r['probability']) for r in saved]);computed=expit(((X[:,:ncols]-np.array(linear['means']))/np.array(linear['scales']))@np.array(linear['weights'])+linear['intercept'])
     np.testing.assert_allclose(linear_p,computed,rtol=0,atol=1e-9)
     linear_metrics=prediction_metrics(y[val],linear_p[val]);require(abs(linear_metrics['average_precision']-old['metrics'][name]['average_precision'])<1e-12,'Baseline AP mismatch')
     candidates=[];best=None
     for depth in cfg['depth_grid']:
      for rounds in cfg['rounds_grid']:
       model=HistGradientBoostingClassifier(max_depth=depth,max_iter=rounds,**SETTINGS)
       st=time.process_time_ns();model.fit(X[train,:ncols],y[train]);fit_ns=time.process_time_ns()-st
       require(model.n_iter_==rounds,'Unexpected early stopping')
       prob=model.predict_proba(X[val,:ncols])[:,1];ap=float(average_precision_score(y[val],prob))
       candidates.append(dict(depth=depth,rounds=rounds,validation_ap=ap,fit_cpu_ns=fit_ns))
       if best is None or ap>best['ap']:best=dict(model=model,ap=ap,depth=depth,rounds=rounds)
     model=best['model'];st=time.process_time_ns();prob=model.predict_proba(X[val,:ncols])[:,1];inference_ns=time.process_time_ns()-st
     path=out/(name+'-trees.joblib');joblib.dump(model,path)
     # Only reload our own newly-written model; never load untrusted pickle files.
     restored=joblib.load(path);np.testing.assert_array_equal(prob,restored.predict_proba(X[val,:ncols])[:,1])
     metrics=prediction_metrics(y[val],prob);save_json(out/(name+'-tree-metrics.json'),metrics)
     with (out/(name+'-validation-predictions.csv')).open('w',newline='') as f:
      w=csv.writer(f);w.writerow([*KEYS,'probability'])
      for i,probability in zip(np.flatnonzero(val),prob):w.writerow([features[i][k] for k in KEYS]+[repr(float(probability))])
     train_prob=model.predict_proba(X[train,:ncols])[:,1]
     record['models'][name]=dict(feature_names=names[:ncols],selected_depth=best['depth'],selected_rounds=best['rounds'],candidates=candidates,
       logistic_ap=linear_metrics['average_precision'],logistic_brier=linear_metrics['brier'],tree_ap=metrics['average_precision'],tree_brier=metrics['brier'],
       training_tree_ap=float(average_precision_score(y[train],train_prob)),training_tree_brier=float(np.mean((train_prob-y[train])**2)),
       inference_cpu_ns=inference_ns,model_sha256=digest(path),model_file_bytes=path.stat().st_size,reload_parity='exact',model_path=str(path))
    models=record['models'];record['logistic_feature_gain']=models['history_ivf']['logistic_ap']-models['history']['logistic_ap'];record['tree_feature_gain']=models['history_ivf']['tree_ap']-models['history']['tree_ap'];record['feature_gain_change']=record['tree_feature_gain']-record['logistic_feature_gain']
    save_json(out/'comparison.json',record);results.append(record)
    print(f"seed{seed} {family}: logistic feature gain={record['logistic_feature_gain']:+.6f}; tree feature gain={record['tree_feature_gain']:+.6f}",flush=True)
 for path,sha in frozen.items():require(digest(path)==sha,'Input/source changed: '+path)
 save_json(a.output/'summary.json',dict(status='complete',scope='prediction_only_validation_selected_diagnostic',final_test_used=False,cpp_tree_inference=False,cache_evaluation=False,selected_tree_models=16,candidate_fits=64,elapsed_seconds=time.perf_counter()-started,comparisons=results))
 lines=['# Boosted-tree diagnostic','','Prediction-only development validation. Existing IVF256 features/labels and logistic predictions are hash-checked and row-aligned. No final test, no C++ tree inference, no learned-cache runs.','', '| Seed | Workload | Logistic history AP | Logistic +IVF AP | Tree history AP | Tree +IVF AP | Logistic feature gain | Tree feature gain |','|---|---|---:|---:|---:|---:|---:|---:|']
 for r in results:
  h=r['models']['history'];v=r['models']['history_ivf'];lines.append(f"| {r['seed']} | {r['family']} | {h['logistic_ap']:.6f} | {v['logistic_ap']:.6f} | {h['tree_ap']:.6f} | {v['tree_ap']:.6f} | {r['logistic_feature_gain']:+.6f} | {r['tree_feature_gain']:+.6f} |")
 lines+=['','Four candidates per tree feature set, with identical tuning budget; existing logistic fits used three C values. Fit only training; validation chooses settings; no validation refit. Quantile bins are learned from training only; early stopping disabled. Exact AP ties choose shallower then fewer rounds. Class prevalence, candidate scores, selected settings, Brier/train diagnostics and model hashes are in comparison.json; full PR/calibration in tree-metrics.json.','', 'All differences are validation-selected and exploratory. Workload seeds are not independent datasets; no hypothesis-wide or cache-benefit conclusion follows from this diagnostic. Joblib models require the recorded sklearn environment and are not portable C++ artifacts. Never load untrusted pickle/joblib files.']
 (a.output/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
