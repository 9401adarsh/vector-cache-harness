"""Causal feature/label/model plumbing. Development validation, never final-test inference."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time
import warnings
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .artifacts import digest, file_entry, write_manifest, load_manifest
from .capacity_check import FAMILIES, provenance, require, save_json
from .feature_reference import export_reference, labels_for_rows


def prediction_metrics(labels, probabilities):
    y=np.asarray(labels,dtype=np.int8); p=np.asarray(probabilities,dtype=np.float64)
    require(len(y)==len(p) and len(y)>0 and np.isin(y,[0,1]).all() and
            np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid prediction examples')
    order=np.argsort(-p,kind='stable'); scores=p[order]; positives=y[order].cumsum()
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(y)-1]
    total=int(y.sum()); ap=0.; previous_recall=0.; curve=[]
    for end in ends:
        precision=float(positives[end]/(end+1)); recall=float(positives[end]/total) if total else None
        if total:
            ap+=(recall-previous_recall)*precision; previous_recall=recall
        curve.append(dict(threshold=float(scores[end]),precision=precision,reuse_recall=recall,
                          selected_examples=int(end+1),true_positives=int(positives[end])))
    bins=np.minimum((p*10).astype(int),9); calibration=[]
    for b in range(10):
        selected=bins==b; count=int(selected.sum())
        calibration.append(dict(lower=b/10,upper=(b+1)/10,count=count,
                                mean_probability=float(p[selected].mean()) if count else None,
                                observed_reuse=float(y[selected].mean()) if count else None))
    return dict(examples=len(y),positives=total,negatives=len(y)-total,prevalence=total/len(y),
                average_precision=float(ap) if total else None,brier=float(np.mean((p-y)**2)),
                precision_recall=curve,calibration=calibration)


def fit_select(train_x,train_y,validation_x,validation_y,C_grid,max_iter=1000,tol=1e-6,seed=0):
    require(len(np.unique(train_y))==2,'Logistic regression needs both training classes')
    scaler=StandardScaler().fit(train_x)
    tx=scaler.transform(train_x); vx=scaler.transform(validation_x)
    candidates=[]; best=None
    with threadpool_limits(limits=1):
        for c in sorted(set(C_grid)):
            started=time.process_time_ns()
            model=LogisticRegression(C=c,l1_ratio=0.,solver='lbfgs',max_iter=max_iter,tol=tol,random_state=seed)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always',ConvergenceWarning); model.fit(tx,train_y)
            require(not any(isinstance(w.message,ConvergenceWarning) for w in seen),'Solver did not converge; investigate before completing')
            elapsed=time.process_time_ns()-started
            prediction=model.predict_proba(vx)[:,1]
            metrics=prediction_metrics(validation_y,prediction)
            ap=metrics['average_precision']
            candidates.append(dict(C=float(c),validation_ap=ap,fit_cpu_ns=elapsed,iterations=int(model.n_iter_[0])))
            if best is None or (ap is not None and (best['ap'] is None or ap>best['ap'])):
                best=dict(model=model,ap=ap,C=float(c))
    return dict(model=best['model'],scaler=scaler,selected_C=best['C'],candidates=candidates,
                selection='validation_average_precision_smaller_C_on_exact_ties' if best['ap'] is not None else 'undefined_validation_AP_smallest_C')


def bootstrap_delta(y,a,b,positions,phase_ids,repetitions,block_queries,seed):
    blocks={}
    for i,(position,phase) in enumerate(zip(positions,phase_ids)):
        blocks.setdefault((int(phase),(int(position)-1)//block_queries),[]).append(i)
    strata={}
    for (phase,_),indices in blocks.items(): strata.setdefault(phase,[]).append(np.asarray(indices))
    rng=np.random.default_rng(seed); deltas=[]
    # sklearn's grouped-threshold AP avoids repeatedly constructing full report objects.
    from sklearn.metrics import average_precision_score
    for _ in range(repetitions):
        chosen=[]
        for group in strata.values():
            chosen.extend(group[i] for i in rng.integers(0,len(group),size=len(group)))
        indices=np.concatenate(chosen)
        if y[indices].sum():
            deltas.append(float(average_precision_score(y[indices],b[indices])-average_precision_score(y[indices],a[indices])))
    return dict(method='paired_query_block_bootstrap_stratified_by_shift_phase',block_queries=block_queries,
                blocks=len(blocks),blocks_per_phase={str(k):len(v) for k,v in strata.items()},
                degenerate_resampling=all(len(v)==1 for v in strata.values()),
                repetitions=repetitions,defined_resamples=len(deltas),
                percentile_95=np.quantile(deltas,[.025,.975]).tolist() if deltas else None,
                limitation='Exploratory validation-selected models; few blocks and highly overlapping labels do not support final claims.')


def plot_metrics(path,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,m in metrics.items():
        curve=m['precision_recall']
        if m['positives']:
            axes[0].step([0]+[r['reuse_recall'] for r in curve],[1]+[r['precision'] for r in curve],where='pre',label=name)
        if name in ('history','history_ivf'):
            bins=[r for r in m['calibration'] if r['count']]
            axes[1].plot([r['mean_probability'] for r in bins],[r['observed_reuse'] for r in bins],marker='o',label=name)
            for r in bins: axes[1].annotate(str(r['count']),(r['mean_probability'],r['observed_reuse']),fontsize=7)
    axes[0].set(xlabel='Reuse recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02))
    axes[1].plot([0,1],[0,1],'k--',linewidth=.7)
    axes[1].set(xlabel='Mean predicted reuse probability',ylabel='Observed reuse rate (labels show bin counts)',xlim=(0,1),ylim=(0,1.02))
    for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.suptitle('Integration validation — inspect class balance before drawing conclusions')
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('index','workloads','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--feature-config',type=Path,default=root/'configs/features.json')
    parser.add_argument('--config',type=Path,default=root/'configs/reuse-training.json')
    parser.add_argument('--binary',type=Path,default=root/'build/harness-runtime')
    parser.add_argument('--score-binary',type=Path,default=root/'build/harness-score')
    args=parser.parse_args(); require(not args.output.exists(),'Output must be new')
    started=time.perf_counter()
    cfg=json.loads(args.feature_config.read_text()); training=json.loads(args.config.read_text())
    extended_count=training.get('extended_feature_count',15)
    require(extended_count in (12,15),'Extended feature count must be 12 or 15')
    horizon=int(training['horizon_queries']); require(horizon>0,'Positive label horizon required')
    index=load_manifest(args.index)
    prov=provenance(root,args.binary.resolve(),{'features':args.feature_config.resolve(),'training':args.config.resolve()})
    prov.update(score_binary_sha256=digest(args.score_binary),sklearn_version=sklearn.__version__,
                numpy_version=np.__version__,threads=1,scope='validation_selected_development',extended_feature_count=extended_count)
    args.output.mkdir(parents=True); save_json(args.output/'provenance.json',prov)
    save_json(args.output/'feature-config.json',cfg); save_json(args.output/'training-config.json',training)
    reports=[]
    for family in FAMILIES:
        trace_path=args.workloads/family/'manifest.json'; trace=load_manifest(trace_path)
        family_dir=args.output/family; family_dir.mkdir()
        feature_dir=family_dir/'features'
        result=subprocess.run([str(args.binary),'export-features','--config',str(args.feature_config),'--index',str(args.index),
                               '--trace',str(trace_path),'--output',str(feature_dir)],capture_output=True,text=True)
        (family_dir/'feature-export.log').write_text(result.stdout+result.stderr)
        require(result.returncode==0,'Feature export failed: '+str(family_dir/'feature-export.log'))
        meta=json.loads((feature_dir/'features.json').read_text())
        require(meta['index_id']==index['artifact_id'] and meta['trace_id']==trace['artifact_id'] and
                meta['config_sha256']==digest(args.feature_config),'Feature provenance mismatch')
        reference=export_reference(args.index,trace_path,cfg); reference_rows=reference['rows']; names=reference['feature_names']
        require(meta['feature_names']==names and meta['rows']==len(reference_rows),'Feature schema/count mismatch')
        with (feature_dir/'features.csv').open(newline='') as f: exported=list(csv.DictReader(f))
        require(len(exported)==len(reference_rows),'Feature row count mismatch')
        X=np.asarray([[float(r[n]) for n in names] for r in exported])
        ref=np.asarray([r['features'] for r in reference_rows])
        np.testing.assert_allclose(X,ref,rtol=0,atol=1e-12)
        for c,r in zip(exported,reference_rows):
            require(c['split']==r['split'] and all(int(c[k])==r[k] for k in ('query_event_id','partition_id','split_query_index')),'Feature row identities differ')
        fpath,fid=write_manifest(feature_dir,'causal_features',{'features':file_entry(feature_dir/'features.csv')},
                                  {'feature_schema':'h1_features_v1','feature_names':names,'config':cfg},
                                  {'index':index['artifact_id'],'trace':trace['artifact_id']})
        labels=labels_for_rows(reference_rows,trace_path,horizon)
        label_path=family_dir/'labels.csv'
        with label_path.open('w',newline='') as f:
            writer=csv.writer(f); writer.writerow(['query_event_id','partition_id','split','split_query_index','reuse_label'])
            for row,label in zip(reference_rows,labels):
                writer.writerow([row[k] for k in ('query_event_id','partition_id','split','split_query_index')]+['' if label<0 else int(label)])
        _,label_id=write_manifest(family_dir,'offline_reuse_labels',{'labels':file_entry(label_path)},
                                 {'horizon_queries':horizon,'incomplete_tail':'unlabeled','feature_id':fid},
                                 {'trace':trace['artifact_id']})
        splits=np.array([r['split'] for r in reference_rows]); positions=np.array([r['split_query_index'] for r in reference_rows])
        train=(splits=='train')&(labels>=0); val=(splits=='validation')&(labels>=0)
        require(train.any() and val.any(),'No complete training/validation label windows')
        y=labels[val]; training_prevalence=float(labels[train].mean())
        metrics={'constant_training_prevalence':prediction_metrics(y,np.full(len(y),training_prevalence))}
        rate=np.divide(np.expm1(X[val,4]),np.minimum(positions[val]-1,cfg['windows'][1]),
                       out=np.zeros(len(y)),where=positions[val]>1).clip(0,1)
        freq=np.ones(len(rate)); nonone=rate<1
        freq[nonone]=-np.expm1(horizon*np.log1p(-rate[nonone]))
        metrics['recent_frequency_independence_reference']=prediction_metrics(y,freq)
        family_report=dict(family=family,trace_id=trace['artifact_id'],feature_id=fid,label_id=label_id,
                           feature_config_sha256=digest(args.feature_config),feature_cpu_ns=meta['feature_cpu_ns'],
                           feature_engine_metadata_bytes=meta['metadata_bytes'],feature_parity_max_abs=float(np.max(np.abs(X-ref))),
                           training_examples=int(train.sum()),training_positives=int(labels[train].sum()),
                           validation_examples=len(y),validation_positives=int(y.sum()),
                           excluded_incomplete_rows=int((labels<0).sum()),label_horizon_queries=horizon,
                           evaluation_scope='validation_selected_development',extended_feature_count=extended_count,models={})
        predictions={}
        if len(np.unique(labels[train]))<2:
            family_report['status']='skipped_single_class_training'
        else:
            family_report['status']='fit_verified'
            for name,columns in [('history',8),('history_ivf',extended_count)]:
                fitted=fit_select(X[train,:columns],labels[train],X[val,:columns],y,training['C_grid'],
                                  max_iter=training['max_iter'],tol=training['tol'],seed=training['seed'])
                model,scaler=fitted['model'],fitted['scaler']
                artifact=dict(schema_version=1,feature_schema='h1_features_v1',feature_names=names[:columns],
                              transforms=['already_applied']*columns,means=scaler.mean_.tolist(),scales=scaler.scale_.tolist(),
                              weights=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                              training_provenance=dict(index_id=index['artifact_id'],feature_config_sha256=digest(args.feature_config),
                                  feature_id=fid,label_id=label_id,trace_id=trace['artifact_id'],feature_config=cfg,
                                  training_config=training,sklearn_version=sklearn.__version__,family=family,
                                  selected_C=fitted['selected_C'],selection=fitted['selection'],fit_split='train',selection_split='validation',
                                  no_validation_refit=True,final_test_used=False))
                model_path=family_dir/(name+'-model.json'); save_json(model_path,artifact)
                with threadpool_limits(limits=1):
                    py_start=time.process_time_ns(); prob=model.predict_proba(scaler.transform(X[:,:columns]))[:,1]
                    python_cpu=time.process_time_ns()-py_start
                score_dir=family_dir/(name+'-scores')
                result=subprocess.run([str(args.score_binary),'--model',str(model_path),'--features',str(feature_dir/'features.csv'),'--output',str(score_dir)],capture_output=True,text=True)
                (family_dir/(name+'-score.log')).write_text(result.stdout+result.stderr)
                require(result.returncode==0,'Runtime prediction failed: '+str(family_dir/(name+'-score.log')))
                with (score_dir/'predictions.csv').open(newline='') as f: scored=list(csv.DictReader(f))
                require(len(scored)==len(prob),'Prediction row count mismatch')
                runtime=np.asarray([float(r['probability']) for r in scored]); difference=float(np.max(np.abs(runtime-prob)))
                require(difference<=1e-9,'Runtime probabilities disagree with sklearn')
                for sr,fr in zip(scored,exported):
                    require(all(sr[k]==fr[k] for k in ('query_event_id','partition_id','split','split_query_index')),'Prediction identity mismatch')
                score_meta=json.loads((score_dir/'scores.json').read_text())
                require(score_meta['model_sha256']==digest(model_path) and score_meta['features_sha256']==digest(feature_dir/'features.csv'),'Score provenance mismatch')
                metrics[name]=prediction_metrics(y,runtime[val]); predictions[name]=runtime[val]
                family_report['models'][name]=dict(feature_count=columns,selected_C=fitted['selected_C'],candidates=fitted['candidates'],
                    model_path=model_path.name,model_sha256=digest(model_path),runtime_probability_max_abs=difference,
                    inference_cpu_ns=score_meta['inference_cpu_ns'],python_batch_inference_cpu_ns=python_cpu,
                    inference_rows=len(prob),inference_scope='batched_scaling_and_sigmoid_excludes_feature_extraction_and_io')
            ap_a=metrics['history']['average_precision']; ap_b=metrics['history_ivf']['average_precision']
            family_report['delta_ap_extended_minus_history']=None if ap_a is None or ap_b is None else ap_b-ap_a
            phases=np.zeros(len(y),dtype=int)
            if family=='shifting_hotspots':
                interval=trace['settings']['shift_interval']; train_queries=trace['settings']['split_events'][0]
                phases=(train_queries+positions[val]-1)//interval
            family_report['paired_bootstrap']=bootstrap_delta(y,predictions['history'],predictions['history_ivf'],positions[val],phases,
                training['bootstrap_repetitions'],training['bootstrap_block_queries'],training['seed'])
        family_report['metrics']=metrics
        family_report['interpretation']='Validation-selected development result, not final-test confirmation; inspect class balance, workload realism and cache outcomes separately.'
        save_json(family_dir/'prediction-report.json',family_report)
        plot_metrics(family_dir/'prediction-diagnostics.png',metrics)
        reports.append(family_report)
        print(f'{family}: verified; validation negatives={len(y)-int(y.sum())}, delta_AP={family_report.get("delta_ap_extended_minus_history")}',flush=True)
    require(digest(args.binary)==prov['binary_sha256'] and digest(args.score_binary)==prov['score_binary_sha256'],'Binary changed during run')
    for path,sha in prov['source_build_config_sha256'].items(): require(digest(path)==sha,'Source/build/config changed: '+path)
    lines=['# H1 reuse prediction — development validation','',
           f'**Validation-selected models, not held-out confirmation.** Reuse horizon: {horizon} queries. Class counts appear below; assess representativeness before drawing conclusions. No test queries were used.',
           '', '| Workload | Validation positives / examples | History AP | History + IVF AP | Delta AP |', '|---|---:|---:|---:|---:|']
    for r in reports:
        m=r['metrics']; a=m.get('history',{}).get('average_precision'); b=m.get('history_ivf',{}).get('average_precision'); delta=r.get('delta_ap_extended_minus_history')
        lines.append(f"| {r['family']} | {r['validation_positives']} / {r['validation_examples']} | {a} | {b} | {delta} |")
    lines+=['','AP groups equal scores. Reports include full PR curves, prevalence, Brier scores, ten fixed calibration bins and bin counts, constant/frequency references, selected C and CPU timings.',
            'Each scaler/model was fitted on training labels only. C was selected on validation; there was no validation refit. Bootstrap intervals are exploratory and selection-biased, with very few query blocks.',
            ('History + IVF adds four geometric inputs (current and previous mean rank/distance); co-access and spatial activity are excluded.' if extended_count==12 else 'History + IVF combines geometry AND co-access workload history; any difference cannot be attributed to geometry alone.'),
            'Prediction quality is not cache-policy performance; replay exported models with learned_cache_run to evaluate admission/eviction.','',
            *[f"- [{r['family']} diagnostics]({r['family']}/prediction-diagnostics.png) / [full metrics]({r['family']}/prediction-report.json)" for r in reports]]
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    save_json(args.output/'summary.json',dict(status='complete',scope='validation_selected_development',extended_feature_count=extended_count,model_pairs=len([r for r in reports if r['status']=='fit_verified']),
        final_test_used=False,held_out_confirmation_pending=True,elapsed_seconds=time.perf_counter()-started,active_effort='unmeasured',workloads=reports))


if __name__=='__main__':
    main()
