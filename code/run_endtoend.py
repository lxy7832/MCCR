"""Fresh checkpoint -> Base probability in RAM -> frozen MCCR scorer."""
import argparse,pathlib,json,sys,importlib,os,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import run_mccr

def main():
 p=argparse.ArgumentParser();p.add_argument('--base-kind',choices=['sthgcn','lstpm','lstpm_nyc'],required=True);p.add_argument('--base-config',required=True);p.add_argument('--mccr-config',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);cp=pathlib.Path(a.base_config).resolve();base=json.loads(cp.read_text(encoding='utf-8-sig'));cfg=run_mccr.resolve_config(a.mccr_config);blocked=[]
 for key,value in list(base['resources'].items()):
  if value is not None:base['resources'][key]=str((cp.parent/pathlib.Path(value)).resolve())
 if base['resources'].get('reference_prediction'):blocked.append(base['resources'].pop('reference_prediction'))
 base.pop('reference_prediction_sha256',None);base.get('sha256',{}).pop('reference_prediction',None)
 for key in ['probabilities','canonical_rank']:
  if cfg['resolved'].get(key):blocked.append(str(cfg['resolved'].pop(key)))
  cfg.get('sha256',{}).pop(key,None);cfg.get('resources',{}).pop(key,None)
 assert cfg['backbone']==('STHGCN' if a.base_kind=='sthgcn' else 'LSTPM')
 if a.base_kind=='lstpm_nyc':assert cfg['city']=='nyc'
 if a.base_kind=='lstpm':assert cfg['city']!='nyc'
 if a.base_kind=='sthgcn' and cfg['city']!='nyc':assert cfg.get('diagnostic'), 'Main5 requires diagnostic status'
 assert int(cfg['seed'])==int(base.get('seed',1))
 forbidden={str(pathlib.Path(v).resolve()) for v in blocked}
 def no_historical_predictions(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   path=str(pathlib.Path(os.fsdecode(args[0])).resolve())
   if path in forbidden:raise PermissionError('HISTORICAL_PREDICTION_INPUT_FORBIDDEN:'+path)
 sys.addaudithook(no_historical_predictions)
 effective=out/'base_input_config.json';effective.write_text(json.dumps(base,ensure_ascii=False,indent=2),encoding='utf-8');module=importlib.import_module('run_'+a.base_kind);prediction,ids,labels,base_result=module.main(effective,out/'base',return_prediction=True)
 assert not base_result['reference_comparison_performed'];assert prediction.ndim==2 and np.isfinite(prediction).all() and len(prediction)==len(ids)==len(labels)
 result=run_mccr.infer(cfg,out/'mccr',base_prediction=(prediction,ids,labels));summary=dict(experiment_id=cfg['experiment_id'],base_kind=a.base_kind,n_test=len(ids),base_checkpoint_sha256=base.get('checkpoint_sha256',base.get('sha256',{}).get('checkpoint')),base_probability_dtype=str(prediction.dtype),prediction_source=result['prediction_source'],fresh_probability_tensor_sha256=result['fresh_probability_tensor_sha256'],historical_predictions_blocked=sorted(forbidden),historical_prediction_input_used=False,full_probability_file_saved=False,base_metrics=result['base_metrics'],mccr_metrics=result['mccr_metrics'],diagnostic=cfg.get('diagnostic',False),base_result=str(out/'base/result.json'),mccr_result=str(out/'mccr/result.json'))
 (out/'result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
