from pathlib import Path
import numpy as np,json,hashlib
import argparse
a=argparse.ArgumentParser();a.add_argument('--source-project',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
r=args.source_project.resolve();folder=r/'CAMERA_READY_AUTORUN_20261120/paired';records=[];sources=[]
for f in sorted(folder.glob('*.npz')):
 with np.load(f,allow_pickle=False) as z:
  if not {'base_rank','mccr_rank'}.issubset(z.files):continue
  city,seed=f.stem.rsplit('_seed',1)
  sha=hashlib.sha256(f.read_bytes()).hexdigest();source=f.relative_to(r).as_posix();sources.append(dict(path=source,sha256=sha))
  for model,key in [('STHGCN','base_rank'),('STHGCN+MCCR','mccr_rank')]:
   a=z[key];assert a.ndim==1 and np.all(a>=1)
   metric={**{f'Recall@{k}':float((a<=k).mean()) for k in [1,5,10,20]},'NDCG@5':float(np.where(a<=5,1/np.log2(a+1),0).mean()),'MRR':float((1/a).mean())}
   records.append(dict(model=model,dataset='Foursquare-NYC' if city=='nyc' else 'Massive-STEPS',city=city,seed=int(seed),k=20,queries=len(a),metrics=metric,statistical_scope='per-query mean within a single frozen model seed',source=source,source_sha256=sha))
obj=dict(record_type='metrics_derived_from_historical_formal_query_ranks',generator='extract_formal_ranks.py (workspace)',sources=sources,records=records)
p=args.output;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2),encoding='utf-8');print('Formal rank-derived records',len(records),'sources',len(sources))
