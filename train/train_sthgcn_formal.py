def main():
 """Formal STHGCN trainer adapted from the extracted source; epoch-boundary resume."""
 import argparse,pathlib,sys,json,hashlib,os,random,types
 import numpy as np,pandas as pd,torch,yaml
 PACKAGE=pathlib.Path(__file__).resolve().parents[1]
 ROOT=pathlib.Path(os.environ.get('MCCR_RUN_ROOT',str(PACKAGE))).resolve()
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);ap.add_argument('--training-config',required=True);a=ap.parse_args()
 cp=pathlib.Path(a.config).resolve();spec=json.loads(cp.read_text(encoding='utf8'));out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 def resource(k):return (cp.parent/spec['resources'][k]).resolve()
 sys.path[:0]=[str(PACKAGE/'code/src/sthgcn_runtime'),str(PACKAGE/'code/src/sthgcn_runtime/utils'),str(PACKAGE/'code/src')]
 from poi_core.io import safe_torch,safe_pickle,sha
 for k,h in spec['sha256'].items():assert sha(resource(k))==h,(k,'SHA_MISMATCH')
 raw=yaml.safe_load(resource('source_config').read_text(encoding='utf8')); assert raw==yaml.safe_load(resource('default_config').read_text(encoding='utf8'))
 raw['run_args'].update(seed=int(spec['seed']),device='cuda:0',do_train=True,do_validate=True,do_test=False)
 cfg=types.SimpleNamespace(**{k:types.SimpleNamespace(**v) for k,v in raw.items()});cfg.model_args.sizes=[int(x) for x in str(cfg.model_args.sizes).split('-')]
 import utils;utils.get_data_dir=lambda _:str(resource('data'))
 from utils.sys_util import seed_torch
 original_load=torch.load
 def guarded_load(path,*args,**kwargs):
  torch.load=original_load
  try:return safe_torch(path)
  finally:torch.load=guarded_load
 torch.load=guarded_load;pd.read_pickle=lambda path,*args,**kwargs:safe_pickle(path)
 from dataset import LBSNDataset
 from layer import NeighborSampler
 from model import STHGCN
 from metric import recall,ndcg,map_k,mrr
 training=json.loads(pathlib.Path(a.training_config).read_text(encoding='utf8'));epochs=int(training['epochs'])

 assert epochs==int(cfg.run_args.epoch)==20 and not training.get('max_batches') and not training.get('max_validation_batches')
 assert int(cfg.run_args.max_steps)==100000 and int(cfg.run_args.valid_steps)==200
 source_hashes={k:sha(resource(k)) for k in spec['sha256']};source_hashes['data']=hashlib.sha256(json.dumps({f.name:sha(f) for f in sorted(resource('data').iterdir()) if f.is_file()},sort_keys=True).encode()).hexdigest();signature=hashlib.sha256(json.dumps((dict(seed=spec['seed'],source=source_hashes,training=training) if spec.get('active_train_sample_ids') is None else dict(seed=spec['seed'],source=source_hashes,training=training,active_ids=spec['active_train_sample_ids'])),sort_keys=True).encode()).hexdigest()
 if not torch.cuda.is_available():raise RuntimeError('Formal STHGCN requires CUDA; refusing CPU substitution')
 torch.set_num_threads(4);seed_torch(int(spec['seed']))
 dataset=LBSNDataset(cfg)
 for key in ['spatial_slots','num_user','num_poi','num_category','padding_poi_id','padding_user_id','padding_poi_category','padding_hour_id','padding_weekday_id']:setattr(cfg.dataset_args,key,getattr(dataset,key))
 model=STHGCN(cfg).cuda()
 train_sampler=NeighborSampler(dataset.x,dataset.edge_index,dataset.edge_attr,intra_jaccard_threshold=cfg.model_args.intra_jaccard_threshold,inter_jaccard_threshold=cfg.model_args.inter_jaccard_threshold,edge_t=dataset.edge_t,edge_delta_t=dataset.edge_delta_t,edge_type=dataset.edge_type,sizes=cfg.model_args.sizes,sample_idx=dataset.sample_idx_train if spec.get('active_train_sample_ids') is None else torch.as_tensor(spec['active_train_sample_ids'],dtype=torch.long),node_idx=dataset.node_idx_train,edge_delta_s=dataset.edge_delta_s,max_time=dataset.max_time_train,label=dataset.label_train,batch_size=cfg.run_args.batch_size,num_workers=cfg.run_args.num_workers,shuffle=True,pin_memory=True)
 validation=NeighborSampler(dataset.x,dataset.edge_index,dataset.edge_attr,intra_jaccard_threshold=cfg.model_args.intra_jaccard_threshold,inter_jaccard_threshold=cfg.model_args.inter_jaccard_threshold,edge_t=dataset.edge_t,edge_delta_t=dataset.edge_delta_t,edge_type=dataset.edge_type,sizes=cfg.model_args.sizes,sample_idx=dataset.sample_idx_valid,node_idx=dataset.node_idx_valid,edge_delta_s=dataset.edge_delta_s,max_time=dataset.max_time_valid,label=dataset.label_valid,batch_size=cfg.run_args.eval_batch_size,num_workers=cfg.run_args.num_workers,shuffle=False,pin_memory=True)
 optimizer=torch.optim.Adam(model.parameters(),lr=cfg.run_args.learning_rate);current_lr=float(cfg.run_args.learning_rate);warmup=cfg.run_args.warm_up_steps or (len(spec.get('active_train_sample_ids',dataset.sample_idx_train))//cfg.run_args.batch_size*cfg.run_args.epoch//2);global_step=0;start_epoch=0;best=0.;selected_step=None;history=[];losses=[]
 resume_path=out/'resume_state.pt'
 if resume_path.exists():
  state=original_load(resume_path,map_location='cpu',weights_only=False);assert state['signature']==signature,'RESUME_INPUT_SIGNATURE_MISMATCH'
  model.load_state_dict(state['model_state_dict'],strict=True);current_lr=float(state['current_lr']);optimizer=torch.optim.Adam(model.parameters(),lr=current_lr);optimizer.load_state_dict(state['optimizer_state_dict']);global_step=int(state['global_step']);start_epoch=int(state['next_epoch']);warmup=float(state['warmup']);best=float(state['best']);selected_step=state['selected_step'];history=state['history'];losses=state['losses']
  random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
  print(json.dumps(dict(stage='resume',next_epoch=start_epoch,global_step=global_step,selected_step=selected_step)),flush=True)
 
 def atomic_torch(path,obj):
  tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
 def evaluate():
  model.eval();all_pred=[];all_label=[];loss_list=[]
  with torch.no_grad():
   for row in validation:
    n=len(row.sample_idx);model.eval_batch_size=n;row=row.to('cuda:0');out_logits,loss=model(dict(x=row.x,edge_index=row.adjs_t,edge_attr=row.edge_attrs,split_index=int(row.adjs_t[1].storage.row().max()),delta_ts=row.edge_delta_ts,delta_ss=row.edge_delta_ss,edge_type=row.edge_types),label=row.y[:,0],mode='validate')
    assert out_logits.shape[0]==n and torch.isfinite(out_logits).all() and torch.isfinite(loss)
    all_pred.append(torch.sort(out_logits,descending=True)[1].cpu());all_label.append(row.y[:,:1].cpu());loss_list.append(float(loss.cpu()))
  pred=torch.cat(all_pred);label=torch.cat(all_label);rec={k:float(recall(label,pred,k).cpu()) for k in [1,5,10,20]};nd={k:float(ndcg(label,pred,k).cpu()) for k in [1,5,10,20]};maps={k:float(map_k(label,pred,k).cpu()) for k in [1,5,10,20]};return rec,nd,maps,float(mrr(label,pred).cpu()),float(np.mean(loss_list))
 
 for epoch in range(start_epoch,epochs):
  if global_step>=cfg.run_args.max_steps:break
  model.train();epoch_losses=[]
  for batch in train_sampler:
   model.train()
   n=len(batch.sample_idx);model.batch_size=n;batch=batch.to('cuda:0');optimizer.zero_grad();_,loss=model(dict(x=batch.x,edge_index=batch.adjs_t,edge_attr=batch.edge_attrs,split_index=int(batch.adjs_t[1].storage.row().max()),delta_ts=batch.edge_delta_ts,delta_ss=batch.edge_delta_ss,edge_type=batch.edge_types),label=batch.y[:,0])
   if not torch.isfinite(loss):raise FloatingPointError('NONFINITE_TRAIN_LOSS')
   loss.backward();optimizer.step();value=float(loss.detach().cpu());epoch_losses.append(value);losses.append(value)
   if global_step%20==0:
    print(json.dumps(dict(stage='train',epoch=epoch,step=global_step,loss=value)),flush=True)
   if global_step%cfg.run_args.valid_steps==0:
    rec,nd,maps,valid_mrr,vloss=evaluate();selection=4*rec[1]+rec[20];item=dict(epoch=epoch,step=global_step,validation_recall=rec,validation_ndcg=nd,validation_map=maps,validation_mrr=valid_mrr,validation_loss=vloss,selection_value=selection);history.append(item)
    if selection>best:
     best=selection;selected_step=global_step;atomic_torch(out/'checkpoint.pt',dict(model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),sizes=cfg.model_args.sizes,step=global_step,current_learning_rate=current_lr,warm_up_steps=warmup,cooldown_rate=cfg.run_args.cooldown_rate,validation_metrics=rec,selection_metric='4*validation Recall@1+validation Recall@20',selection_value=selection,training_signature=signature,smoke_test=False))
    (out/'validation_history.json').write_text(json.dumps(history,indent=2));print(json.dumps(dict(stage='validation',**item)),flush=True)
   if global_step>=warmup:
    current_lr/=10;optimizer=torch.optim.Adam(model.parameters(),lr=current_lr);warmup*=cfg.run_args.cooldown_rate
   global_step+=1
   if global_step>=cfg.run_args.max_steps:break
  model_state={'signature':signature,'next_epoch':epoch+1,'global_step':global_step,'current_lr':current_lr,'warmup':warmup,'best':best,'selected_step':selected_step,'history':history,'losses':losses,'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
  atomic_torch(resume_path,model_state)
  progress=dict(epoch_completed=epoch+1,global_step=global_step,selected_step=selected_step,best_selection=best,current_lr=current_lr,signature=signature);(out/'PROGRESS.json').write_text(json.dumps(progress,indent=2));print(json.dumps(dict(stage='epoch_complete',**progress)),flush=True)
  if global_step>=cfg.run_args.max_steps:break
 if not (out/'checkpoint.pt').exists():raise RuntimeError('No validation-selected checkpoint was written')
 result=dict(seed=int(spec['seed']),epochs_completed=int(json.loads((out/'PROGRESS.json').read_text())['epoch_completed']) if (out/'PROGRESS.json').exists() else start_epoch,batches=global_step,best_selection_value=best,selected_step=selected_step,selection_metric='4*validation Recall@1+validation Recall@20',validation_history=history,training_config=training,source_config_sha256=source_hashes['source_config'],data_sha256=source_hashes['data'],smoke_test=False,resume_supported='epoch-boundary full model/optimizer/Python/NumPy/CPU+CUDA RNG snapshot')
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(stage='complete',epochs=result['epochs_completed'],steps=global_step,best=best,selected_step=selected_step)),flush=True)

if __name__ == '__main__':
 import multiprocessing
 multiprocessing.freeze_support()
 main()
