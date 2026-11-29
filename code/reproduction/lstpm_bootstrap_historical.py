from common import *
import traceback,pickle
from run_mccr import resolve_config
guard('cross_model_statistics',20_000_000)
rng=np.random.default_rng(42); rows=[]; provenance=[]; failures=[]; grouped={}
def values(r):
 return {'Recall@1':(r<=1).astype(float),'Recall@5':(r<=5).astype(float),'NDCG@5':np.where(r<=5,1/np.log2(r+1),0),'MRR':1/r}
def compare(city,seed,name,b,m,source):
 assert b.shape==m.shape and b.ndim==1
 for metric,v in values(m).items():
  d=v-values(b)[metric];boot=np.empty(10000);null=np.empty(10000)
  for start in range(0,10000,100):
   boot[start:start+100]=d[rng.integers(len(d),size=(100,len(d)))].mean(1)
   null[start:start+100]=(d*rng.choice([-1,1],size=(100,len(d)))).mean(1)
  p=(1+int(np.sum(np.abs(null)>=abs(d.mean())-1e-15)))/10001
  rows.append(dict(city=city,seed=seed,comparison=name,metric=metric,queries=len(d),observed_delta=float(d.mean()),ci2_5=float(np.quantile(boot,.025)),ci97_5=float(np.quantile(boot,.975)),randomization_p=p,replicates=10000,bootstrap_seed=42,scope='query sampling conditional on fixed trained models',source=str(source)))
  grouped[(city,seed,name,metric)]=(boot,float(d.mean()))
def check_order(b,m):
 assert b.shape==m.shape
 assert np.array_equal(np.sort(b[:,:20],axis=1),np.sort(m[:,:20],axis=1))
 assert np.array_equal(b[:,20:],m[:,20:])
for city in CITIES:
 for seed in ([1] if city=='nyc' else [0,1,2]):
  try:
   c=resolve_config(CODE/f'configs/templates/LSTPM_{city}_seed{seed}_A.json');r=c['resolved']
   with np.load(r['canonical_rank'],allow_pickle=False) as z:
    b=z['base_order'];m=z['mccr_order'];ids=z['sample_id' if city=='nyc' else 'qid']
    y=z['labels'] if 'labels' in z else None
   with np.load(r['probabilities'],allow_pickle=False) as z:
    pid=z['sample_id' if city=='nyc' else 'qid'];py=z['labels']
   assert len(np.unique(ids))==len(ids)
   lookup={int(q):int(label) for q,label in zip(pid,py)}
   aligned=np.array([lookup[int(q)] for q in ids]);assert y is None or np.array_equal(y,aligned);y=aligned
   if city!='nyc':
    with open(r['data'],'rb') as f:data=pickle.load(f)
    truth={int(q['qid']):int(q['trace'][6]) for q in data['records']['test']}
    assert np.array_equal(y,[truth[int(q)] for q in ids])
   check_order(b,m)
   compare(city,seed,'LSTPM+MCCR-LSTPM Base',ranks(b,y),ranks(m,y),r['canonical_rank'])
   provenance.append(dict(city=city,seed=seed,model='LSTPM',queries=len(y),identity_labels_candidates_tail_checked=True,source=str(r['canonical_rank']),protocol='within LSTPM only; Main5 not paired with STHGCN'))
   print(f'LSTPM {city} {seed} verified',flush=True)
  except Exception:failures.append(dict(city=city,seed=seed,error=traceback.format_exc()))
try:
 c,p,ids,y,base,mccr=formal('nyc',1)
 meta=ROOT/'08_基线对比/DLCM_official/formal_adapter_data/nyc_seed1/adapter_meta.npz'
 with np.load(meta,allow_pickle=False) as z:
  candidates=z['test_candidates'];ab=z['test_base_order'];ay=z['test_labels'];aid=z['test_ids']
 assert np.array_equal(ids,aid) and np.array_equal(y,ay) and np.array_equal(base,ab)
 assert np.array_equal(candidates,base[:,:20])
 for name in ['DLCM','SetRank']:
  try:
   path=DATA/f'assets/VALIDATION/预测输出/{name}_nyc_seed1/prediction_repeat1.npz'
   with np.load(path,allow_pickle=False) as z:
    if name=='DLCM':
     assert np.array_equal(z['sample_id'],np.array([f't{i:06d}' for i in ids]))
     # Official generate_ranklist(...,reverse_input=True) reverses candidate indices.
     top=np.take_along_axis(candidates,19-z['candidate_rank'],axis=1)
    else:
     assert np.array_equal(z['sample_id'],ids) and np.array_equal(z['candidate_ids'],candidates)
     top=z['top20']
   assert np.array_equal(np.sort(top,axis=1),np.sort(candidates,axis=1))
   order=base.copy();order[:,:20]=top
   compare('nyc',1,f'MCCR-{name}',ranks(order,y),ranks(mccr,y),path)
   provenance.append(dict(city='nyc',seed=1,model=name,queries=len(y),identity_labels_candidates_tail_checked=True,source=str(path),protocol='frozen shared STHGCN NYC seed1 candidates; DLCM official reverse-input adapter'))
  except Exception:failures.append(dict(model=name,error=traceback.format_exc()))
except Exception:failures.append(dict(stage='shared_baseline_pairing',error=traceback.format_exc()))
for seed in [0,1,2]:
 for metric in ['Recall@1','Recall@5','NDCG@5','MRR']:
  keys=[(city,seed,'LSTPM+MCCR-LSTPM Base',metric) for city in MAIN5]
  if all(k in grouped for k in keys):
   boot=np.mean([grouped[k][0] for k in keys],axis=0)
   rows.append(dict(city='Main5_equal_city',seed=seed,comparison='LSTPM+MCCR-LSTPM Base',metric=metric,observed_delta=float(np.mean([grouped[k][1] for k in keys])),ci2_5=float(np.quantile(boot,.025)),ci97_5=float(np.quantile(boot,.975)),replicates=10000,bootstrap_seed=42,scope='independent query draws per city, equal-city mean; fixed models'))
testrows=[r for r in rows if 'randomization_p' in r];ordered=sorted(testrows,key=lambda r:r['randomization_p']);running=0
for i,r in enumerate(ordered):
 running=max(running,min(1,(len(ordered)-i)*r['randomization_p']));r['holm_p_all_cross_model_metrics']=running
csvout(OUT/'cross_model_bootstrap_results.csv',rows)
csvout(OUT/'statistical_significance.csv',testrows)
csvout(OUT/'cross_backbone_pairing_audit.csv',provenance)
dump(OUT/'cross_model_statistics_errors.json',failures)
(OUT/'STATISTICAL_ANALYSIS_REPORT.md').write_text('# Statistical analysis\n\nCross-model results are in cross_model_bootstrap_results.csv; original STHGCN results remain in paired_bootstrap_results.csv. Each uses 10,000 paired query draws, seed 42. Randomization tests use 10,000 sign flips with plus-one correction; Holm family comprises all cross-model city/seed/metric tests. Main5 uses equal city weights. These intervals exclude model-training uncertainty. LSTPM NYC has one formal seed. LSTPM Main5 is evaluated within its own protocol, never paired against STHGCN Main5. Pairing assertions and failures are retained separately.\n',encoding='utf8')
unit_result(OUT/'results/13_cross_model_statistics','PASS' if not failures else 'UNVERIFIED',comparisons=len(rows),failures=len(failures))
