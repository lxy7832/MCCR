import os,sys,json,csv,shutil,datetime
from pathlib import Path
import numpy as np
OUT=Path(os.environ['MCCR_REPLAY_OUTPUT']).resolve();OUT.mkdir(parents=True,exist_ok=True)
PROJECT=Path(os.environ['MCCR_SOURCE_PROJECT']).resolve()
CODE=PROJECT/'nextpoi/POI_Code'
DATA=PROJECT/'nextpoi/POI_Data'
ROOT=DATA/'assets/MCCR_PROJECT'
sys.path[:0]=[str(CODE),str(CODE/'src')]
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
SEEDS=[1,2,42,7,11]
MAIN5=['melbourne','sydney','palembang','tokyo','tangerang']
CITIES=['nyc']+MAIN5
def dump(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf8');os.replace(tmp,p)
def csvout(path,rows,fields=None):
 rows=list(rows);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 keys=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['status','reason']
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def guard(task,estimate=2_000_000,intensive=False):
 free=shutil.disk_usage('C:/').free;size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
 row={'time':datetime.datetime.now().isoformat(),'task':task,'free_bytes':free,'output_bytes':size,'estimated_additional_bytes':estimate,'warning_3GB':size>=3_000_000_000,'storage_intensive':intensive}
 with (OUT/'disk_preflight.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
 print(json.dumps(row),flush=True)
 if (intensive and free<10_000_000_000) or free<estimate+300_000_000:raise RuntimeError('DISK_BUDGET_BLOCKED')
def branch(city,seed):
 from run_mccr import resolve_config
 return resolve_config(CODE/f'configs/templates/STHGCN_{city}_seed{seed}_A.json')
def formal(city,seed):
 import pandas as pd
 from poi_core.io import load_probs
 cfg=branch(city,seed);r=cfg['resolved'];p,ids,saved=load_probs(r['probabilities'])
 y=pd.read_csv(r['data']/'test_sample.csv').PoiId.to_numpy(np.int64)
 assert np.array_equal(ids,np.arange(len(y)))
 if saved is not None:assert np.array_equal(y,saved)
 order=np.load(r['canonical_rank'],mmap_mode='r',allow_pickle=False)
 assert order.shape==p.shape and order.dtype.kind in 'iu'
 base=np.argsort(-p,axis=1,kind='stable')
 assert np.array_equal(np.sort(order[:,:20],axis=1),np.sort(base[:,:20],axis=1)),'candidate identity mismatch'
 assert np.array_equal(order[:,20:],base[:,20:]),'formal tail mismatch'
 return cfg,p,ids,y,base,order
def ranks(order,y):
 hits=order==y[:,None];assert np.all(hits.sum(1)==1);return hits.argmax(1)+1
def metrics(rr):
 return {**{f'Recall@{k}':float(np.mean(rr<=k)) for k in [1,5,10,20]},'NDCG@5':float(np.where(rr<=5,1/np.log2(rr+1),0).mean()),'MRR':float((1/rr).mean())}
def unit_result(directory,status='PASS',**kw):
 dump(Path(directory)/'task_result.json',dict(status=status,**kw))
 lines=['# Current experiment status','']
 for f in sorted((OUT/'results').glob('*/task_result.json')):
  x=json.loads(f.read_text(encoding='utf8'));lines.append(f"- {f.parent.name}: {x.get('status')}")
 lines+=['','Live supervisor and pending/running task state: status.json. Disk use: disk_monitor.csv.']
 for name in ['PROGRESS.md','MORNING_STATUS.md']:(OUT/name).write_text('\n'.join(lines)+'\n',encoding='utf8')

