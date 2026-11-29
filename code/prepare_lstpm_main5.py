"""Build formal Main5 context records from SHA-bound raw and encoded resources."""
import argparse,pathlib,sys,json,pickle,importlib,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'src'))
from poi_core.io import sha,safe_pickle
from prepare_lstpm_nyc import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--write-records',action='store_true');a=p.parse_args();cp=pathlib.Path(a.config).resolve();spec=json.loads(cp.read_text(encoding='utf-8-sig'));out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 resources={k:str((cp.parent/pathlib.Path(v)).resolve()) for k,v in spec['resources'].items()}
 def verify():
  for entry in spec['files']:
   v=(cp.parent/pathlib.Path(entry['path'])).resolve();assert sha(v)==entry['sha256'],str(v)
 verify();city=spec['city'];start=time.monotonic()
 if city=='melbourne':
  from poi_core.lstpm_melbourne_prepare import build
  emitted=build(resources,out)
 else:
  if city not in ['sydney','palembang','tokyo','tangerang']:raise ValueError(city)
  from poi_core.lstpm_main5_prepare import build
  emitted=build(city,resources,out)
 records=emitted['data.pkl'];error=compare(records,safe_pickle(resources['reference_records']));verify();result=dict(city=city,status='PASS' if error is None else 'DIFFERENT',first_difference=error,counts={k:len(v) for k,v in records['records'].items()},comparison='full records/events/catalog/features/padding; existing formal LibCity encoding cache',model_training=False,elapsed_seconds=time.monotonic()-start,full_data_cache_saved=bool(a.write_records))
 if a.write_records:
  if error:raise ValueError('Refuse export of records that differ from formal reference')
  for name,value in emitted.items():
   target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
   if name.endswith('.pkl'):
    with target.open('wb') as f:pickle.dump(value,f,protocol=4)
   else:target.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result))
 if error:raise SystemExit(2)
if __name__=='__main__':main()
