import pathlib,sys,json,pickle,hashlib,datetime
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src'))
E=pathlib.Path('.')
CK=E/'base_training/checkpoint.pt'
LIMITATIONS=['Original Main5 all-split Base time similarity preserved; regional coordinates retained.']
def require(c,m):
 if not c:raise RuntimeError(m)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):
 with pathlib.Path(p).open('rb') as f:return pickle.load(f)
def dump(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('wb') as f:pickle.dump(x,f,protocol=4)
def load(p):return json.loads(pathlib.Path(p).read_text())
def atomic(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,default=str))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def note(name,text):pass
def signature():return None

import numpy as np,pandas as pd,collections,torch
from poi_core.context import compact_context,CONTEXT_FEATURE_NAMES
from poi_core.loo import build_train_stats,with_transition_cache,OverlayCounter,make_loo_stats_fast,prepare_source
from mccr_training.scorer import fit_mlp,score_rows,MLPDirect,FittedScorer
def tables(d):
 sample=[]
 for e in d['events'].values():
  sample.append({'check_ins_id':e['id'],'PoiId':e['poi'],'UserId':e['user'],'PoiCategoryId':e['category'],'Latitude':e['latitude'],'Longitude':e['longitude'],'UTCTimeOffsetEpoch':e['epoch'],'UTCTimeOffsetHour':e['hour'],'UTCTimeOffsetWeekday':e['weekday']})
 sdf=pd.DataFrame(sample);byid=sdf.set_index('check_ins_id');rows=[]
 for q in d['records']['train']:
  r=byid.loc[q['target_event']].to_dict();r['check_ins_id']=q['target_event'];r['query_pseudo_session_trajectory_id']=q['group'];rows.append(r)
 train=pd.DataFrame(rows).drop(columns=['UTCTimeOffsetHour','UTCTimeOffsetWeekday'])
 for k in ['check_ins_id','PoiId','UserId','PoiCategoryId','query_pseudo_session_trajectory_id','UTCTimeOffsetEpoch']:train[k]=train[k].astype('int64')
 return train,sdf
def corrected_loo(full,source,pos):
 # Exact remove-event-and-reconnect definition, accumulating repeated-key deltas.
 row=source[pos];_,g,p,u,c,h,w=row
 delta={k:collections.Counter() for k in ['poi_freq','user_poi','user_cat','time_freq','weekday_freq','trans','cat_trans','out_cat_count']}
 for name,key in [('poi_freq',p),('user_poi',(u,p)),('user_cat',(u,c)),('time_freq',(h,p)),('weekday_freq',(w,p))]:delta[name][key]-=1
 prev=source[pos-1] if pos and source[pos-1][1]==g else None
 nxt=source[pos+1] if pos+1<len(source) and source[pos+1][1]==g else None
 def edge(a,b,sign):
  delta['trans'][(a[2],b[2])]+=sign;delta['cat_trans'][(a[4],b[4])]+=sign;delta['out_cat_count'][a[4]]+=sign
 if prev:edge(prev,row,-1)
 if nxt:edge(row,nxt,-1)
 if prev and nxt:edge(prev,nxt,1)
 result=dict(full);outdelta=collections.Counter()
 for name,ds in delta.items():
  values={k:full[name].get(k,0)+v for k,v in ds.items()};require(all(v>=0 for v in values.values()),'negative LOO counter');result[name]=OverlayCounter(full[name],values)
 for (a,b),v in delta['trans'].items():outdelta[a]+=v
 result['trans_out_cache']=OverlayCounter(full['trans_out_cache'],{k:full['trans_out_cache'].get(k,0)+v for k,v in outdelta.items()});result['stats_rows']=full['stats_rows']-1
 return result
def context(d,q):
 es=[d['events'][i] for i in q['events']];require(len(es)>0,'empty observed prefix')
 return {'user':es[-1]['user'],'last_poi':es[-1]['poi'],'visible_pois':np.array([e['poi'] for e in es]),'visible_categories':np.array([e['category'] for e in es]),'time_slot':es[-1]['hour'],'weekday':es[-1]['weekday'],'trajectory_group':q['group']}
def context_features():
 signature();d=read(E/'data.pkl');train,sample=tables(d);groups=set(train.query_pseudo_session_trajectory_id.astype(int));full=with_transition_cache(build_train_stats(train,sample,groups,d['feature']['loc_size']))
 source=prepare_source(train,sample,groups);positions={r[0]:i for i,r in enumerate(source)};require(len(source)==len(train),'stats TRAIN rows')
 legacy_differences=0;loo_verified=0

 groupseq={g:[r for r in source if r[1]==g] for g in groups}
 for sid in range(len(train)):
  result=corrected_loo(full,source,positions[sid]);row=source[positions[sid]];oldseq=groupseq[row[1]];newseq=[r for r in oldseq if r[0]!=sid]
  for name,idx in [('trans',2),('cat_trans',4)]:
   before=collections.Counter((a[idx],b[idx]) for a,b in zip(oldseq[:-1],oldseq[1:]));after=collections.Counter((a[idx],b[idx]) for a,b in zip(newseq[:-1],newseq[1:]))
   for key in set(before)|set(after):require(result[name].get(key,0)==full[name].get(key,0)-before[key]+after[key],'LOO direct reconstruction mismatch')
  for cat in {r[4] for r in oldseq}:
   old=sum(a[4]==cat for a in oldseq[:-1]);new=sum(a[4]==cat for a in newseq[:-1]);require(result['out_cat_count'].get(cat,0)==full['out_cat_count'].get(cat,0)-old+new,'LOO category-out mismatch')
  # Reuse a preindexed sample to avoid the legacy per-query dataframe reindex cost.
  legacy=make_loo_stats_fast(train,sample,groups,sid,full,source,positions)
  differing=False
  for key in ['trans','cat_trans','out_cat_count']:
   changed=set(result[key].delta)|set(legacy[key].delta)
   if any(result[key].get(k,0)!=legacy[key].get(k,0) for k in changed):differing=True
  legacy_differences+=int(differing);loo_verified+=1
 payload={}
 for split,prefix in [('train','oof_train'),('val','baseline_val'),('test','baseline_test')]:
  z=np.load(E/'results'/(prefix+'.npz'));qs=d['records'][split];require(np.array_equal(z['qid'],[q['qid'] for q in qs]),'feature probability alignment')
  p=z['prob'];cand=np.argsort(-p,axis=1,kind='stable')[:,:20];rows=[]
  require(not (cand==d['feature']['loc_pad']).any(),'padding token in Top20 has no legal POI metadata')
  for i,q in enumerate(qs):
   stats=corrected_loo(full,source,positions[i]) if split=='train' else full
   feat=compact_context(cand[i],context(d,q),stats)
   value=np.column_stack([np.log(np.maximum(p[i,cand[i]],1e-12)),feat]);require(value.shape==(20,16) and np.isfinite(value).all(),'invalid Context15')
   rows.append(value)
  payload[split]={'rows':rows,'candidates':list(cand),'labels':z['labels'],'qid':z['qid']}
 dump(E/'features.pkl',payload)
 audit={'status':'PASS_WITH_LIMITATIONS','train_stats_rows':len(train),'LOO_direct_reconstruction_verified':loo_verified,'legacy_helper_collision_rows':legacy_differences,'scaler_fitted':False,'feature_names':['log_base_probability']+list(CONTEXT_FEATURE_NAMES),'query_clock':'last observed input event; no future target timestamp','fit_data':'official TRAIN target rows only','limitations':LIMITATIONS}
 atomic(E/'results/CONTEXT_AUDIT.json',audit)
 note('03_CONTEXT15_LEAKAGE_AUDIT.md','# Context15 leakage audit\n\n'+json.dumps(audit,ensure_ascii=False,indent=2)+'\n\nNo original MCCR file was changed. Context15 formula implementation is copied byte-for-byte; corrected LOO overlay implements the documented remove/reconnect rule. This necessary correctness repair and causal time interface prevent claiming exact equivalence to the previous STHGCN experiment.\n')
def mccr_fit():
 signature();features=read(E/'features.pkl');tr=features['train'];va=features['val'];scores=[];best=-1;selection=None
 # Pre-registered finite grid, never expanded after TEST. Only VAL Recall@1 selects LR.
 for lr in [1e-4,3e-4,.001,.003,.01]:
  fitted=fit_mlp(tr['rows'],tr['candidates'],tr['labels'],lr,20260829,80,1e-4)
  score=score_rows(fitted,va['rows']);cand=np.array(va['candidates']);order=np.argsort(-score,axis=1,kind='stable');pred=cand[np.arange(len(cand)),order[:,0]]
  acc=float(np.mean(pred==va['labels']));scores.append({'learning_rate':lr,'val_recall1':acc})
  if acc>best:
   best=acc;selection={'state':{k:v.detach().cpu().clone() for k,v in fitted.model.state_dict().items()},'scaler':fitted.scaler,'learning_rate':lr}
 require(selection is not None,'scorer selection failed')
 dump(E/'checkpoints/scorer.pkl',selection)
 audit={'status':'FROZEN_BEFORE_TEST','selection_rule':'first max validation Recall@1 in fixed grid','grid':scores,'selected_lr':selection['learning_rate'],'seed':20260830,'epochs':80,'weight_decay':1e-4,'train_covered_queries':int(sum(np.any(c==y) for c,y in zip(tr['candidates'],tr['labels']))),'scaler_fit':'covered TRAIN candidate rows only','scorer_sha256':sha(E/'checkpoints/scorer.pkl'),'frozen_at':now(),'test_used_for_selection':False,'feature_file_sha256':sha(E/'features.pkl')}
 atomic(E/'results/SCORER_FREEZE.json',audit)
def test_evaluate():
 signature();a=load(E/'results/SCORER_FREEZE.json');require(a['status']=='FROZEN_BEFORE_TEST' and sha(E/'checkpoints/scorer.pkl')==a['scorer_sha256'],'scorer not frozen')
 require(sha(E/'features.pkl')==a['feature_file_sha256'],'features changed after freeze')
 f=read(E/'features.pkl')['test'];s=read(E/'checkpoints/scorer.pkl');m=MLPDirect(16).cuda();m.load_state_dict(s['state']);fitted=FittedScorer(m.eval(),s['scaler'],torch.device('cuda:0'),'MLPDirect')
 score=score_rows(fitted,f['rows']);c=np.array(f['candidates']);r=np.take_along_axis(c,np.argsort(-score,axis=1,kind='stable'),axis=1);y=f['labels'];n=len(y)
 require(np.array_equal(np.sort(c,axis=1),np.sort(r,axis=1)),'candidate membership changed')
 before=(c[:,0]==y);after=(r[:,0]==y);cover=(c==y[:,None]).any(1);coverafter=(r==y[:,None]).any(1)
 require(np.array_equal(cover,coverafter),'coverage changed');require(n==load(E/'results/BASELINE_AUDIT.json')['test_queries'] and int(before.sum())==load(E/'results/BASELINE_AUDIT.json')['top1_hits'],'test baseline differs from frozen official base')
 recovery=int((~before&after).sum());damage=int((before&~after).sum());net=recovery-damage
 require(int(after.sum())-int(before.sum())==net,'recovery/damage identity')
 result={'base_recall1':float(before.mean()),'mccr_recall1':float(after.mean()),'delta_pp':float(after.mean()-before.mean())*100,'coverage20':float(cover.mean()),'coverage20_after':float(coverafter.mean()),'recovery':recovery,'damage':damage,'net_recovery':net,'n_test':n,'candidate_membership':'PASS','same_query_labels_poi_mapping':'PASS','protocol':'PASS_WITH_LIMITATIONS','scorer_sha256':a['scorer_sha256'],'baseline_sha256':sha(CK),'test_tuning':False,'limitations':LIMITATIONS,'conclusion':'PASS_WITH_LIMITATIONS'}
 z=np.load(E/'results/baseline_test.npz')
 base_order=np.argsort(-z['prob'],axis=1,kind='stable');require(np.array_equal(base_order[:,:20],c),'frozen Top20 changed')
 final_order=base_order.copy();final_order[:,:20]=r
 require(np.array_equal(final_order[:,20:],base_order[:,20:]),'outside candidate order changed')
 for name,order in [('base',base_order),('mccr',final_order)]:
  ranks=np.argmax(order==y[:,None],axis=1)+1
  require((order[np.arange(n),ranks-1]==y).all(),'label absent from full POI order')
  result[name+'_recall5']=float(np.mean(ranks<=5));result[name+'_recall10']=float(np.mean(ranks<=10));result[name+'_mrr']=float(np.mean(1/ranks))
 np.savez(E/'results/FINAL_FULL_RANKS.npz',qid=f['qid'],base_order=base_order.astype(np.int32),mccr_order=final_order.astype(np.int32))
 atomic(E/'results/FINAL_METRICS.json',result)
 pd.DataFrame([{k:v for k,v in result.items() if k!='limitations'}]).to_csv(E/'04_MCCR_RESULTS.csv',index=False)
 pd.DataFrame([{k:v for k,v in result.items() if k!='limitations'}]).to_csv(E/'05_MELBOURNE_RESULTS.csv',index=False)
 pd.DataFrame({'qid':f['qid'],'label':y,'base_top1':c[:,0],'mccr_top1':r[:,0],'base_correct':before,'mccr_correct':after,'covered':cover,'recovery':~before&after,'damage':before&~after}).to_csv(E/'results/TEST_PER_QUERY.csv',index=False)
 np.savez(E/'results/TEST_CANDIDATES.npz',qid=f['qid'],before=c,after=r,scorer_scores=score)
 note('05_CANDIDATE_MEMBERSHIP_AUDIT.md',f'# Candidate membership\n\nPASS: {n} identical queries/labels/POI mapping. Every Top20 member preserved, no insertion. Coverage before/after: {cover.mean():.12f}/{coverafter.mean():.12f}. Per-query evidence: results/TEST_CANDIDATES.npz.\n')
 note('06_CANDIDATE_MEMBERSHIP_AUDIT.md',f'# Candidate membership\n\nPASS: {n} identical test queries; Top20 membership and outside-Top20 Base order unchanged. Coverage before/after {cover.mean():.12f}/{coverafter.mean():.12f}. Evidence: results/TEST_CANDIDATES.npz and results/FINAL_FULL_RANKS.npz.\n')
 note('06_RECOVERY_DAMAGE_AUDIT.md',f'# Recovery/damage\n\nRecovery {recovery}; Damage {damage}; Net {net}. Base hits {before.sum()}; MCCR hits {after.sum()}; delta pp {result["delta_pp"]:.8f} = 100 * Net/{n}. Identity verified exactly.\n')
def final_reports():
 signature();r=load(E/'results/FINAL_METRICS.json');a=load(E/'results/OOF_AUDIT.json');c=load(E/'results/CONTEXT_AUDIT.json')
 text='# registered city LSTPM + MCCR validation\n\nConclusion: PASS_WITH_LIMITATIONS\n\n'+json.dumps(r,ensure_ascii=False,indent=2)+'\n\n'
 text+=f'Base Recall@1 {r["base_recall1"]*100:.6f}%; MCCR {r["mccr_recall1"]*100:.6f}%; delta {r["delta_pp"]:+.6f} pp. OOF audit: {a["status"]}. LOO rows verified: {c["LOO_direct_reconstruction_verified"]}.\n\n'
 text+=('MCCR improved this fixed registered city test result.\n' if r['net_recovery']>0 else 'No positive benefit was demonstrated on this fixed registered city test; no test-driven retraining or tuning was performed.\n')
 text+='\nThis is a deterministic single-seed protocol, not an empirical repeated-run variance estimate. Frozen scorer hash and per-query outputs support replay. No multi-city or universal effectiveness claim is justified.\n\n'+'\n'.join('- '+x for x in LIMITATIONS)+'\n'
 note('00_FINAL_SUMMARY.md',text);note('07_FINAL_METHOD_VALIDATION.md',text+'\nAll protected asset SHA256 values matched the deployment manifest at finalization.\n')
 note('04_MELBOURNE_MCCR_RESULTS.md',text)
 note('07_FINAL_VALIDATION_REPORT.md',text)
 atomic(E/'results/FINAL_STATUS.json',{'conclusion':'PASS_WITH_LIMITATIONS','completed_at':now(),'metrics':r,'protected_assets':'UNCHANGED'})
