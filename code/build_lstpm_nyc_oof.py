"""Rebuild NYC LSTPM OOF using frozen outer assignment and original inner selection."""
import argparse,json,pathlib,pickle,subprocess,sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src'))
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src/lstpm_nyc_runtime'))
from poi_core.io import sha,safe_torch
from lstpm_nyc_runtime import lstpm_data
from lstpm_adapter import LSTPMAdapter
from lstpm_vectorized import enable_vectorized

def main():
 p=argparse.ArgumentParser();p.add_argument('--preparation-config',required=True,type=pathlib.Path);p.add_argument('--config',required=True,type=pathlib.Path);p.add_argument('--training-config',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);p.add_argument('--max-batches',type=int);p.add_argument('--max-validation-batches',type=int);a=p.parse_args()
 if a.max_batches is not None and a.max_batches<1:p.error('positive training smoke limit required')
 if a.max_validation_batches is not None and a.max_batches is None:p.error('truncated validation requires smoke training limit')
 cp=a.preparation_config.resolve();spec=json.loads(cp.read_text(encoding='utf-8-sig'));resources={k:(v if k=='width' else str((cp.parent/v).resolve())) for k,v in spec['resources'].items()}
 for e in spec['files']:
  if sha((cp.parent/e['path']).resolve())!=e['sha256']:raise ValueError('preparation input SHA256 mismatch')
 lstpm_data.configure(resources);assignment=pd.read_csv(resources['assignment']).sort_values('sample_id').reset_index(drop=True)
 if set(assignment.fold_id)!=set([0,1,2]) or not assignment.sample_id.is_unique:raise ValueError('Expected original unique fixed three-fold assignment')
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);parts=[];fold_reports=[]
 for fold in [0,1,2]:
  records=lstpm_data.build_records('nyc',fold);fold_dir=out/f'fold{fold}';fold_dir.mkdir();record_path=fold_dir/'records.pkl'
  with record_path.open('wb') as f:pickle.dump(records,f,protocol=4)
  cmd=[sys.executable,str(pathlib.Path(__file__).resolve().parent/'train_lstpm_nyc.py'),'--config',str(a.config.resolve()),'--training-config',str(a.training_config.resolve()),'--records',str(record_path),'--output',str(fold_dir/'training')]
  if a.max_batches is not None:cmd+=['--max-batches',str(a.max_batches)]
  if a.max_validation_batches is not None:cmd+=['--max-validation-batches',str(a.max_validation_batches)]
  subprocess.run(cmd,check=True)
  payload=safe_torch(fold_dir/'training/checkpoint.pt');model=LSTPMAdapter(payload['config'],records['width'],records['tim_sim_matrix'],device='cuda',history_policy='current_prefix_only');enable_vectorized(model);model.load_state_dict(payload['model_state_dict'],strict=True);model.eval();arrays=[]
  with torch.inference_mode():
   for start in range(0,len(records['heldout']),20):
    lp=model.predict_canonical(model.collate(records['heldout'][start:start+20])).cpu().numpy().astype(np.float64);prob=np.exp(lp);prob/=prob.sum(1,keepdims=True)
    if not np.isfinite(prob).all():raise FloatingPointError('nonfinite heldout probabilities')
    arrays.append(prob.astype(np.float32))
  probs=np.concatenate(arrays);ids=np.asarray([r['sample_id'] for r in records['heldout']],dtype=np.int64);labels=np.asarray([r['target'] for r in records['heldout']],dtype=np.int64);expected=assignment[assignment.fold_id==fold]
  if not np.array_equal(ids,expected.sample_id) or not np.array_equal(labels,expected.label):raise ValueError('heldout identity/labels mismatch')
  np.savez_compressed(fold_dir/'heldout_predictions.npz',sample_id=ids,labels=labels,probabilities=probs)
  report=dict(fold=fold,queries=len(ids),checkpoint_sha256=sha(fold_dir/'training/checkpoint.pt'),records_sha256=sha(record_path),heldout_prediction_sha256=sha(fold_dir/'heldout_predictions.npz'),audit=records['audit'],training_result=json.loads((fold_dir/'training/result.json').read_text()))
  (fold_dir/'result.json').write_text(json.dumps(report,indent=2));parts.append((ids,labels,probs));fold_reports.append(report);del model;torch.cuda.empty_cache()
 ids=np.concatenate([p[0] for p in parts]);labels=np.concatenate([p[1] for p in parts]);probs=np.concatenate([p[2] for p in parts]);ix=np.argsort(ids,kind='stable');ids=ids[ix];labels=labels[ix];probs=probs[ix]
 if not np.array_equal(ids,assignment.sample_id) or len(np.unique(ids))!=len(ids):raise ValueError('OOF missing or duplicate IDs')
 if not np.array_equal(labels,assignment.label) or not np.allclose(probs.sum(1),1,atol=1e-5):raise ValueError('OOF labels or normalization invalid')
 np.savez_compressed(out/'oof_predictions.npz',sample_id=ids,labels=labels,fold_id=assignment.fold_id.to_numpy(),probabilities=probs)
 result=dict(status='SMOKE_EXECUTION_PASS' if a.max_batches else 'OOF_GENERATION_COMPLETE',seed=json.loads(a.config.read_text())['seed'],queries=len(ids),folds=3,outer_assignment_sha256=sha(resources['assignment']),output_sha256=sha(out/'oof_predictions.npz'),all_original_ids_once=True,group_disjointness_checked=True,no_official_validation_or_test_in_fold_selection=True,smoke_test=bool(a.max_batches),formal_training_result=not bool(a.max_batches),scope='NYC dedicated LSTPM protocol only; does not establish Main5 or STHGCN OOF generation',fold_reports=fold_reports)
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='fold_reports'}))
if __name__=='__main__':main()
