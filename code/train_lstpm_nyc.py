"""Train NYC LSTPM with delivered config and validation Recall@1 selection."""
import argparse,json,pathlib,random,sys,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src'))
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src/lstpm_nyc_runtime'))
from poi_core.io import safe_pickle,safe_torch,sha
from lstpm_adapter import LSTPMAdapter
from lstpm_vectorized import enable_vectorized

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=pathlib.Path);p.add_argument('--training-config',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);p.add_argument('--max-batches',type=int);p.add_argument('--max-validation-batches',type=int);p.add_argument('--records',type=pathlib.Path,help='Explicit independently prepared records, including audited OOF folds');a=p.parse_args()
 if a.max_batches is not None and a.max_batches<1:p.error('positive --max-batches required')
 if a.max_validation_batches is not None and (a.max_validation_batches<1 or a.max_batches is None):p.error('truncated validation allowed only in limited training smoke')
 cp=a.config.resolve();spec=json.loads(cp.read_text(encoding='utf-8-sig'));override=json.loads(a.training_config.read_text(encoding='utf-8-sig'));seed=int(spec['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(3)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 def resource(key):
  value=(cp.parent/spec['resources'][key]).resolve()
  if spec.get('sha256',{}).get(key) and sha(value)!=spec['sha256'][key]:raise ValueError(key+': SHA256 mismatch')
  return value
 data_path=a.records.resolve() if a.records else resource('data');data=safe_pickle(data_path);payload=safe_torch(resource('checkpoint'));cfg=dict(payload['config']);cfg.pop('device',None)
 required=['batch_size','learning_rate','L2','max_epoch','clip','lr_step','lr_decay','schedule_threshold','early_stop_lr']
 missing=[k for k in required if k not in cfg]
 if missing:raise ValueError('Delivered training protocol missing: '+str(missing))
 audit=data.get('audit',{})
 if 'heldout' in data:
  groups=[set(audit[k]) for k in ['actual_training_groups','inner_validation_groups','heldout_group_ids']]
  if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError('OOF groups overlap')
  if not all(groups) or audit.get('forbidden_history_events')!=0:raise ValueError('OOF fold audit missing or invalid')
 training=dict(batch_size=cfg['batch_size'],learning_rate=cfg['learning_rate'],weight_decay=cfg['L2'],epochs=cfg['max_epoch']);training.update(override)
 if not data['train'] or not data['val']:raise ValueError('nonempty training and validation required')
 model=LSTPMAdapter(cfg,data['width'],data['tim_sim_matrix'],device='cuda',history_policy='current_prefix_only');enable_vectorized(model)
 optimizer=torch.optim.Adam(model.parameters(),lr=training['learning_rate'],weight_decay=training['weight_decay']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=cfg['lr_step'],factor=cfg['lr_decay'],threshold=cfg['schedule_threshold'])
 output=a.output.resolve();output.mkdir(parents=True,exist_ok=False);best=-1.;best_epoch=None;history=[];batches=0
 for epoch in range(int(training['epochs'])):
  if optimizer.param_groups[0]['lr']<cfg['early_stop_lr']:break
  model.train();ix=np.random.permutation(len(data['train']));loss_total=0.;queries=0
  for start in range(0,len(ix),int(training['batch_size'])):
   chunk=[data['train'][int(i)] for i in ix[start:start+int(training['batch_size'])]];micro=len(chunk)
   while True:
    optimizer.zero_grad(set_to_none=True);batchloss=0.
    try:
     for off in range(0,len(chunk),micro):
      loss=model.calculate_loss(model.collate(chunk[off:off+micro]))
      if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
      loss.backward();batchloss+=float(loss.detach().cpu())
     torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True);optimizer.step();break
    except torch.cuda.OutOfMemoryError:
     optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
     if micro==1:raise
     micro=max(1,micro//2)
   loss_total+=batchloss;queries+=len(chunk);batches+=1
   if a.max_batches and batches>=a.max_batches:break
  model.eval();hits=total=val_batches=0
  with torch.no_grad():
   for start in range(0,len(data['val']),int(training['batch_size'])):
    chunk=data['val'][start:start+int(training['batch_size'])];lp=model.predict_canonical(model.collate(chunk))
    if not torch.isfinite(lp).all():raise FloatingPointError('nonfinite validation scores')
    # Same canonical probabilities and stable NumPy ranking as original selector.
    probs=np.exp(lp.cpu().numpy().astype(np.float64));probs/=probs.sum(1,keepdims=True);top=np.argsort(-probs,axis=1,kind='stable')[:,0];hits+=int(np.sum(top==np.asarray([r['target'] for r in chunk])));total+=len(chunk);val_batches+=1
    if a.max_validation_batches and val_batches>=a.max_validation_batches:break
  recall=hits/total
  if recall>best:
   best=recall;best_epoch=epoch+1
   torch.save(dict(model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},config=cfg,training_config=training,history_policy=model.history_policy,canonical_width=data['width'],tim_sim_matrix=data['tim_sim_matrix'],epoch=best_epoch,validation_metrics={'Recall@1':recall},smoke_test=bool(a.max_batches)),output/'checkpoint.pt')
  scheduler.step(recall);history.append(dict(epoch=epoch+1,train_loss_per_query=loss_total/queries,val_recall_at_1=recall,validation_queries=total,learning_rate=optimizer.param_groups[0]['lr']));(output/'epochs.json').write_text(json.dumps(history,indent=2))
  if a.max_batches and batches>=a.max_batches:break
 if best_epoch is None:raise RuntimeError('no selected checkpoint')
 model.load_state_dict(safe_torch(output/'checkpoint.pt')['model_state_dict'],strict=True)
 result=dict(batches=batches,best_epoch=best_epoch,best_validation_recall=best,selection_metric='validation Recall@1',test_used_for_selection=False,validation_only_selection=True,smoke_test=bool(a.max_batches),validation_truncated=bool(a.max_validation_batches),seed=seed,training_config=training,input_records_sha256=sha(data_path),data_audit=audit,scope='validation-selected training; limited smoke is not formal retraining or historical hardware equivalence')
 (output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
