"""Train Main5 LSTPM using the delivered LibCity configuration and validation rule."""
import argparse,copy,json,pathlib,random,sys
import numpy as np
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src'))
from poi_core.io import safe_pickle,sha
from poi_core.lstpm import LSTPM
from poi_core.batch import BatchPAD

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=pathlib.Path);p.add_argument('--training-config',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);p.add_argument('--max-batches',type=int);p.add_argument('--max-validation-batches',type=int);a=p.parse_args()
 if a.max_batches is not None and a.max_batches<1:p.error('--max-batches must be positive')
 if a.max_validation_batches is not None and (a.max_validation_batches<1 or a.max_batches is None):p.error('limited validation is allowed only for a positive training smoke limit')
 cp=a.config.resolve();spec=json.loads(cp.read_text(encoding='utf-8-sig'));override=json.loads(a.training_config.read_text(encoding='utf-8-sig'));cfg=dict(spec['model_config']);seed=int(spec['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(3)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 data_path=(cp.parent/spec['resources']['data']).resolve()
 if spec.get('sha256',{}).get('data'):assert sha(data_path)==spec['sha256']['data'],'DATA_SHA_MISMATCH'
 data=safe_pickle(data_path);device=torch.device('cuda:0');cfg['device']=device
 # Explicit overrides are recorded; they never replace the published inference weights.
 training={'batch_size':cfg['batch_size'],'learning_rate':cfg['learning_rate'],'weight_decay':cfg['L2'],'epochs':cfg['max_epoch']};training.update(override)
 model=LSTPM(cfg,data['feature']).to(device)
 names={'history_loc':'array of int','history_tim':'array of int','current_loc':'int','current_tim':'int','dilated_rnn_input_index':'no_pad_int','history_avg_distance':'no_pad_float','target':'int','uid':'int'}
 def collate(records):
  batch=BatchPAD(names,data['pad_item'],None)
  for record in records:batch.append(copy.deepcopy(record['trace']))
  batch.padding();batch.to_tensor(device);return batch
 def loader(split,shuffle):return torch.utils.data.DataLoader(data['records'][split],batch_size=training['batch_size'],shuffle=shuffle,num_workers=0,collate_fn=collate)
 if not data['records']['train'] or not data['records']['val']:raise ValueError('TRAIN and validation must both contain real records')
 opts={'adam':torch.optim.Adam,'sgd':torch.optim.SGD,'adagrad':torch.optim.Adagrad,'rmsprop':torch.optim.RMSprop,'sparse_adam':torch.optim.SparseAdam}
 kind=cfg['optimizer'];kw={'lr':training['learning_rate']}
 if kind!='sparse_adam':kw['weight_decay']=training['weight_decay']
 optimizer=opts[kind](model.parameters(),**kw);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=cfg['lr_step'],factor=cfg['lr_decay'],threshold=cfg['schedule_threshold'])
 output=a.output.resolve();output.mkdir(parents=True,exist_ok=False);best=-float('inf');best_epoch=None;best_state=None;history=[];batches=0;topk=cfg['topk'] if isinstance(cfg['topk'],int) else cfg['topk'][0]
 for epoch in range(int(training['epochs'])):
  model.train();losses=[]
  for batch in loader('train',True):
   optimizer.zero_grad(set_to_none=True);loss=model.calculate_loss(batch)
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip']);optimizer.step();losses.append(float(loss.detach().cpu()));batches+=1
   if a.max_batches and batches>=a.max_batches:break
  model.eval();hits=total=val_batches=0;vl=[]
  with torch.no_grad():
   for batch in loader('val',True):
    scores=model.predict(batch);loss=model.calculate_loss(batch)
    if not torch.isfinite(loss) or not torch.isfinite(scores).all():raise FloatingPointError('nonfinite validation')
    labels=batch['target'];hits+=int((scores.topk(min(topk,scores.shape[1]),dim=1).indices==labels[:,None]).any(dim=1).sum());total+=len(labels);vl.append(float(loss.cpu()));val_batches+=1
    if a.max_validation_batches and val_batches>=a.max_validation_batches:break
  recall=hits/total
  if recall>best:best=recall;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};torch.save({'model_state_dict':best_state,'optimizer_state_dict':optimizer.state_dict(),'model_config':dict(spec['model_config']),'training_config':training,'selection_metric':'validation Recall@'+str(topk),'selection_value':recall,'epoch':epoch,'smoke_test':bool(a.max_batches)},output/'checkpoint.pt')
  history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'validation_loss':float(np.mean(vl)),'validation_recall':recall,'validation_queries':total,'validation_batches':val_batches,'learning_rate':optimizer.param_groups[0]['lr']});scheduler.step(recall)
  (output/'epochs.json').write_text(json.dumps(history,indent=2))
  if (a.max_batches and batches>=a.max_batches) or optimizer.param_groups[0]['lr']<cfg['early_stop_lr']:break
 if best_state is None:raise RuntimeError('No validation-selected checkpoint')
 torch.save(torch.get_rng_state(),output/'test_rng.pt')
 model.load_state_dict(best_state,strict=True)
 result={'batches':batches,'best_epoch':best_epoch,'selection_metric':'validation Recall@'+str(topk),'best_validation_recall':best,'validation_only_selection':True,'test_used_for_selection':False,'smoke_test':bool(a.max_batches),'validation_truncated':bool(a.max_validation_batches),'training_config':training,'seed':seed,'formal_protocol_equivalence':'selection/schedule/clip follow delivered LibCity config; smoke overrides are explicitly not a formal training result'}
 (output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
