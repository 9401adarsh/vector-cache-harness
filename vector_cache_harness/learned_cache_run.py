"""Validation-only, equal-total-memory H1 learned-cache comparison."""
import argparse,json,csv,subprocess,time
from pathlib import Path
from .artifacts import load_manifest,digest
from .capacity_check import index_payload,trace_expectations,check_metrics,provenance,require,save_json,FAMILIES

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('index','workloads','models','output'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--tree-models',type=Path)
 p.add_argument('--controls',action='store_true')
 p.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES)
 p.add_argument('--budget-fractions',nargs='+',type=float,default=[.01,.05,.2])
 p.add_argument('--feature-config',type=Path,default=Path('configs/features-8000.json'))
 p.add_argument('--binary',type=Path,default=Path('build/harness-runtime'))
 a=p.parse_args();require(not a.output.exists(),'Output must be new');a.output.mkdir(parents=True)
 root=Path(__file__).resolve().parents[1];start=time.perf_counter()
 index,prepared,counts,payloads=index_payload(a.index);total=sum(payloads);warmup=200
 prov=provenance(root,a.binary.resolve(),{'features':a.feature_config.resolve()})
 model_hashes={str((a.models/f/name).resolve()):digest(a.models/f/name) for f in a.families for name in ('history-model.json','history_ivf-model.json')}
 if a.tree_models:
  model_hashes.update({str((a.tree_models/f/name).resolve()):digest(a.tree_models/f/name) for f in a.families for name in ('history-trees.json','history_ivf-trees.json')})
 prov['model_sha256']=model_hashes;save_json(a.output/'provenance.json',prov)
 rows=[];runs=[];selected=[];controls=[]
 for family in a.families:
  tp=a.workloads/family/'manifest.json';trace=load_manifest(tp)
  expected=trace_expectations(tp,trace,counts,payloads,warmup)
  configs=[]
  for policy in ('lru','gds','tinylfu_lru','history_prediction','ivf_prediction'):
   for mult in ([5,10,20] if policy=='tinylfu_lru' else [None]):
    cfg=dict(policy=policy,warmup_query_events=warmup,request_latency_ms=1,bandwidth_MiB_per_second=100)
    if mult:cfg.update(sketch_width=64,sample_multiplier=mult)
    if policy.endswith('_prediction'):
     model=a.models/family/('history-model.json' if policy=='history_prediction' else 'history_ivf-model.json')
     mp=json.loads(model.read_text())['training_provenance']
     require(mp['trace_id']==trace['artifact_id'] and mp['family']==family,'Wrong workload training provenance')
     cfg.update(model_path=str(model.resolve()),feature_config_path=str(a.feature_config.resolve()),aging_half_life_queries=100)
    configs.append(cfg)
    if a.tree_models and policy.endswith('_prediction'):
     tree=a.tree_models/family/('history-trees.json' if policy=='history_prediction' else 'history_ivf-trees.json')
     tpv=json.loads(tree.read_text())['training_provenance']
     require(tpv['trace_id']==trace['artifact_id'] and tpv['family']==family,'Wrong tree workload provenance')
     configs.append(cfg|dict(model_path=str(tree.resolve()),model_family='hist_gradient_boosting'))
  def run(cfg,label):
   dest=a.output/family/label;dest.parent.mkdir(parents=True,exist_ok=True)
   cp=dest.with_suffix('.json');save_json(cp,cfg)
   result=subprocess.run([str(a.binary),'replay','--config',str(cp),'--index',str(a.index),'--trace',str(tp),'--output',str(dest)],text=True,capture_output=True)
   dest.with_suffix('.log').write_text(result.stdout+result.stderr);require(result.returncode==0,'Replay failed: '+str(dest.with_suffix('.log')))
   m=json.loads((dest/'metrics.json').read_text());return m,cp,dest
  for fraction in a.budget_fractions:
   pct=int(fraction*100);group=[]
   for template in configs:
    cfg=template|{'total_budget_bytes':int(total*fraction)};name=cfg['policy']+('-'+str(cfg['sample_multiplier']) if 'sample_multiplier' in cfg else '')
    if cfg.get('model_family')=='hist_gradient_boosting':name+='-trees'
    m,cp,dest=run(cfg,f'{pct}pct-{name}')
    require(check_metrics(m,expected,cfg,f'{pct}pct',index['artifact_id'],trace['artifact_id'],digest(cp)),'Requested constrained budget produced no pressure')
    if cfg['policy'].endswith('_prediction'):require(m['model_sha256']==model_hashes[cfg['model_path']]==digest(cfg['model_path']),'Model identity mismatch')
    record=dict(feature_count=(len(json.loads(Path(cfg['model_path']).read_text())['feature_names']) if cfg['policy'].endswith('_prediction') else 0),model_family=m.get('model_family','not_applicable'),model_metadata_bytes=m.get('model_metadata_bytes',0),family=family,budget_fraction=fraction,policy=cfg['policy'],sample_multiplier=cfg.get('sample_multiplier'),metadata_bytes=m['policy_metadata_bytes'],payload_capacity_bytes=m['payload_capacity_bytes'],run=str(dest))
    for window in ('cold','warm'):
     row=record|dict(window=window)|m['splits']['validation'][window];rows.append(row)
    group.append((cfg,m,record));runs.append(record)
    if (fraction==.01 or a.controls) and cfg['policy'].endswith('_prediction'):
     for control,budget in [('zero',m['policy_metadata_bytes']),('full',m['policy_metadata_bytes']+total)]:
      cc=cfg|{'total_budget_bytes':budget};cm,ccp,cd=run(cc,f'{pct}pct-'+control+'-'+name)
      check_metrics(cm,expected,cc,control,index['artifact_id'],trace['artifact_id'],digest(ccp));controls.append(str(cd))
   tiny=min([g for g in group if g[0]['policy']=='tinylfu_lru'],key=lambda g:(g[1]['splits']['validation']['warm']['fetched_bytes'],g[0]['sample_multiplier']))
   for cfg,m,record in group:
    if cfg['policy']!='tinylfu_lru' or cfg['sample_multiplier']==tiny[0]['sample_multiplier']:
     selected.append(record|m['splits']['validation']['warm'])
   print(f'{family} {pct}%: {len(group)} candidates verified, TinyLFU multiplier={tiny[0]["sample_multiplier"]}',flush=True)
 for path,sha in model_hashes.items():require(digest(path)==sha,'Model changed during run: '+path)
 require(digest(a.binary)==prov['binary_sha256'],'Binary changed during run')
 for path,sha in prov['source_build_config_sha256'].items():require(digest(path)==sha,'Source/build/config changed: '+path)
 with (a.output/'metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save_json(a.output/'summary.json',dict(status='complete',scope='validation_selected_development_pilot',index_id=index['artifact_id'],runs=len(runs),control_runs=len(controls),final_test_used=False,warmup_queries=warmup,total_payload_bytes=total,selected=selected,controls=controls,elapsed_seconds=time.perf_counter()-start))
 lines=['# Task 8 learned caching — validation pilot','',f'Same query/partition trace within each workload; equal total memory including each policy\'s allocated state. {index["settings"]["partitions"]} partitions; event counts and trace identities are recorded per run. Final test unused. Only validation figures below. First{warmup} queries warm the cache; cold-inclusive results are in metrics.csv.','', 'TinyLFU multiplier selected from5/10/20 by warm validation fetched bytes, ties smaller. Learned half-life fixed100; prediction models were also selected on validation. Results are development comparisons, not unbiased held-out claims.','', '| Workload | Budget | Policy | Fetched GiB | Fetch cost (modeled ms) | Policy CPU ms | Metadata KiB |','|---|---:|---|---:|---:|---:|---:|']
 for r in selected:lines.append(f"| {r['family']} | {r['budget_fraction']:.0%} | {r['policy']} / {r['model_family']} | {r['fetched_bytes']/2**30:.4f} | {r['modeled_fetch_cost_ms']:.1f} | {r['cache_decision_cpu_ns']/1e6:.2f} | {r['metadata_bytes']/1024:.2f} |")
 lines+=['','Fetched bytes are actual simulator miss accounting; storage cost is hypothetical1ms/request +100MiB/s. CPU is measured locally with raw timer overhead; it includes online feature/history updates, inference and cache management for learned policies. It excludes parsing/loading, construction/reset, physical vector search and storage I/O. These are not serving-latency measurements.','', 'All policies scan the same partitions. Zero/full controls and independent replay tests validate accounting. Each row records its model feature count: 12 adds rank/distance inputs only; 15 also includes coaccess/spatial activity. A one-seed positive result needs seed confirmation; final held-out confirmation remains pending.']
 (a.output/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
