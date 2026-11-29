"""Research implementation."""
import json,pathlib,sys,pickle,os
import numpy as np,pandas as pd,torch
PACKAGE=pathlib.Path(__file__).resolve().parents[1]
R=pathlib.Path(os.environ.get('MCCR_RUN_ROOT',str(PACKAGE))).resolve();sys.path.insert(0,str(PACKAGE/'code/src'))
from poi_core.context import build_query_context,compact_context
from poi_core.features import stable_topk,candidate_representation
from poi_core.loo import build_train_stats,with_transition_cache,prepare_source,make_loo_stats_fast
from mccr_training.scorer import fit_mlp,score_rows
from poi_core.rerank import rerank_candidates
COLUMNS='check_ins_id UTCTimeOffset UTCTimeOffsetEpoch pseudo_session_trajectory_id query_pseudo_session_trajectory_id UserId Latitude Longitude PoiId PoiCategoryId PoiCategoryName last_checkin_epoch_time trajectory_id'.split()
def write(path,obj):
 path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8');t.replace(path)
def metrics(order,y):
 assert order.shape[0]==len(y) and np.all(np.sort(order,axis=1)==np.arange(order.shape[1]))
 rank=np.argmax(order==y[:,None],axis=1)+1
 return {**{f'Recall@{k}':float(np.mean(rank<=k)) for k in [1,5,10,20]},**{f'NDCG@{k}':float(np.mean(np.where(rank<=k,1/np.log2(rank+1),0))) for k in [1,5,10,20]},'MRR':float(np.mean(1/rank))}
def tables():
 d=R/'runs/preprocessed';return pd.read_csv(d/'sample.csv'),pd.read_csv(d/'train_sample.csv')[COLUMNS],pd.read_csv(d/'test_sample.csv')[COLUMNS]
def main():
 torch.set_num_threads(4);out=R/'runs/mccr';out.mkdir(exist_ok=True)
 a=pd.read_csv(R/'configs/protocol_inputs/protocol/OOF_CANONICAL_ASSIGNMENT.csv').sort_values('sample_id');sample,tr,te=tables();ids=a.sample_id.to_numpy(np.int64);labels=a.label.to_numpy(np.int64)
 zs=[np.load(R/f'runs/oof/fold_{f}/heldout.npz',allow_pickle=False) for f in [0,1,2]]
 q=np.concatenate([z['sample_id'] for z in zs]);p=np.concatenate([z['probabilities'] for z in zs]);y=np.concatenate([z['labels'] for z in zs]);ix=np.argsort(q);q,p,y=q[ix],p[ix],y[ix]
 assert np.array_equal(q,ids) and len(np.unique(q))==len(ids) and np.array_equal(y,labels) and np.array_equal(y,tr.iloc[ids].PoiId.to_numpy(np.int64))
 assert np.isfinite(p).all();np.savez_compressed(out/'oof_merged.npz',sample_id=q,probabilities=p,labels=y,fold_id=a.fold_id.to_numpy())
 groups=set(a.trajectory_id.astype(int));stats=with_transition_cache(build_train_stats(tr,sample,groups,p.shape[1]));source=prepare_source(tr,sample,groups);pos={row[0]:i for i,row in enumerate(source)}
 contexts=build_query_context(tr,sample,ids,city='palembang');c=stable_topk(p,20);rows=[]
 for i,sid in enumerate(ids):
  loo=make_loo_stats_fast(tr,sample,groups,int(sid),stats,source,pos);rows.append(candidate_representation(p[i],c[i],compact_context(c[i],contexts[int(sid)],loo)))
 assert np.asarray(rows).shape==(len(ids),20,16) and np.isfinite(rows).all()
 np.savez_compressed(out/'training_features.npz',train_features=np.asarray(rows),train_candidates=c,train_labels=labels,sample_id=ids)
 print(json.dumps(dict(stage='mccr_fit',queries=len(ids),covered=int(np.sum(np.any(c==labels[:,None],axis=1))),epochs=80,learning_rate=0.003)),flush=True)
 fitted=fit_mlp(rows,list(c),labels,0.003,1,80,0.0001,effective_seed=1)
 torch.save({'model_state_dict':fitted.model.state_dict(),'training_config':{'ranker_seed':1,'effective_mlp_seed':1,'epochs':80,'learning_rate':0.003,'weight_decay':0.0001}},out/'scorer.pt')
 with (out/'scaler.pkl').open('wb') as f:pickle.dump(fitted.scaler,f)
 with np.load(R/'runs/base_test.npz',allow_pickle=False) as z:pt=z['probabilities'];yt=z['labels'];qt=z['sample_id']
 assert np.array_equal(qt,np.arange(len(te))) and np.array_equal(yt,te.PoiId.to_numpy(np.int64))
 ct=stable_topk(pt,20);tc=build_query_context(te,sample,qt,city='palembang');features=[candidate_representation(pt[i],cc,compact_context(cc,tc[i],stats)) for i,cc in enumerate(ct)]
 scores=score_rows(fitted,features);base=np.argsort(-pt,axis=1,kind='stable');order=rerank_candidates(pt,ct,scores)
 assert np.array_equal(np.sort(order[:,:20],axis=1),np.sort(base[:,:20],axis=1)) and np.array_equal(order[:,20:],base[:,20:])
 np.savez_compressed(out/'test_rankings.npz',sample_id=qt,labels=yt,base_order=base,mccr_order=order,candidate_scores=scores)
 result={'base':metrics(base,yt),'mccr':metrics(order,yt),'queries':len(yt),'oof_queries':len(q),'oof_coverage_exactly_once':True,'candidate_membership_all_preserved':True,'tail_all_preserved':True,'scaler_covered_only':True,'scorer_epochs':80,'base_and_fold_seed':1,'ranker_seed':1,'mlp_effective_seed':1,'assignment_source':'original frozen OOF_CANONICAL_ASSIGNMENT.csv','fold_sizes':a.fold_id.value_counts().sort_index().to_dict()}
 write(out/'result.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
