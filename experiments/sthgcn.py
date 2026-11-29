"""Research implementation."""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,sys
PACKAGE=pathlib.Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def check_inputs(raw):
 import pandas as pd,yaml
 manifest=json.loads((PACKAGE/'configs/protocol_inputs/protocol/input_sha256.json').read_text())
 for name,digest in manifest.items():
  if sha(PACKAGE/name)!=digest:raise ValueError('Protocol input hash mismatch: '+name)
 if sha(raw)!=manifest['data/Main5/palembang_checkins.csv']:raise ValueError('This fixed split/assignment only supports the bundled Palembang CSV')
 cfg=yaml.safe_load((PACKAGE/'configs/protocol_inputs/protocol/default.yml').read_text());assert cfg['run_args']['epoch']==20 and cfg['run_args']['valid_steps']==200
 a=pd.read_csv(PACKAGE/'configs/protocol_inputs/protocol/OOF_CANONICAL_ASSIGNMENT.csv');assert len(a)==3289 and a.sample_id.nunique()==3289 and set(a.fold_id)=={0,1,2}
 return cfg

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all','preprocess','base','oof','mccr','evaluate'],default='all');p.add_argument('--raw',type=pathlib.Path,default=PACKAGE/'data/Main5/palembang_checkins.csv');p.add_argument('--output',type=pathlib.Path);p.add_argument('--check-only',action='store_true',help='Validate imports and packaged inputs; never train or preprocess');a=p.parse_args()
 raw=a.raw.resolve();cfg=check_inputs(raw)
 if a.check_only:
  sys.path[:0]=[str(PACKAGE/'code/src'),str(PACKAGE/'code/src/sthgcn_runtime')]
  import torch,torch_geometric,torch_sparse,torch_scatter
  sys.path.insert(0,str(PACKAGE/'train'))
  import train_sthgcn_formal,infer_sthgcn_full,fit_fresh_mccr,prepare_fresh_sthgcn_data,build_fresh_sthgcn_graph
  sys.path.insert(0,str(PACKAGE/'code/src/sthgcn_runtime/utils'))
  from poi_core.sthgcn_record_prepare import preprocess_std
  from poi_core.sthgcn_graph_prepare import generate_hypergraph_from_file
  from model import STHGCN
  from dataset import LBSNDataset
  from mccr_training.scorer import fit_mlp
  print(json.dumps({'check_only':True,'training_started':False,'protocol_inputs_verified':True,'torch':torch.__version__,'cuda':torch.version.cuda}));return
 if a.output is None:p.error('--output is required unless --check-only')
 r=a.output.resolve();r.mkdir(parents=True,exist_ok=True)
 if r==PACKAGE or PACKAGE in r.parents:p.error('--output must be outside the package directory')
 def copy_once(source,target):
  target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():
   if sha(source)!=sha(target):raise ValueError('Existing run input differs: '+str(target))
  else:shutil.copy2(source,target)
 for source in (PACKAGE/'configs/protocol_inputs').rglob('*'):
  if source.is_file():copy_once(source,r/source.relative_to(PACKAGE))
 copy_once(raw,r/'data/Main5/palembang_checkins.csv')
 (r/'protocol').mkdir(exist_ok=True);(r/'runs').mkdir(exist_ok=True);(r/'logs').mkdir(exist_ok=True)
 env=dict(os.environ,MCCR_RUN_ROOT=str(r),PYTHONHASHSEED='1',PYTHONUNBUFFERED='1')
 def run(stage,script,args,expected):
  if expected.exists():print('SKIP '+stage,flush=True);return
  (r/'runs/STAGE.json').write_text(json.dumps({'stage':stage,'status':'running'}))
  with (r/'logs'/f'{stage}.log').open('a',encoding='utf8') as log:subprocess.run([sys.executable,'-u',str(PACKAGE/'train'/script),*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  if not expected.exists():raise RuntimeError('Missing output for '+stage)
  print('COMPLETE '+stage,flush=True)
 data=r/'runs/preprocessed'
 run('preprocess','prepare_fresh_sthgcn_data.py',['--out',data],data/'PREPROCESS.json')
 run('graph','build_fresh_sthgcn_graph.py',[],data/'GRAPH_BUILD.json')
 if a.stage=='preprocess':return
 import pandas as pd,yaml
 spec={'seed':1,'resources':{'data':str(data),'source_config':str(r/'configs/protocol_inputs/protocol/default.yml'),'default_config':str(r/'configs/protocol_inputs/protocol/default.yml')},'sha256':{k:sha(r/'configs/protocol_inputs/protocol/default.yml') for k in ['source_config','default_config']}}
 def dump(p,obj):p.write_text(json.dumps(obj,indent=2),encoding='utf8')
 dump(r/'protocol/base_fresh.json',spec);copy_once(PACKAGE/'configs/protocol_inputs/protocol/training.json',r/'protocol/training.json')
 cfg['run_args'].update(seed=1,device='cuda:0',do_train=True,do_validate=True,do_test=False);(r/'protocol/effective_sthgcn_seed1.yml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 run('base_training','train_sthgcn_formal.py',['--config',r/'protocol/base_fresh.json','--training-config',r/'protocol/training.json','--output',r/'runs/base_training'],r/'runs/base_training/result.json')
 if a.stage=='base':return
 assignment=pd.read_csv(r/'configs/protocol_inputs/protocol/OOF_CANONICAL_ASSIGNMENT.csv');tr=pd.read_csv(data/'train_sample.csv')
 assert (tr.iloc[assignment.sample_id].PoiId.to_numpy()==assignment.label.to_numpy()).all()
 assert (tr.iloc[assignment.sample_id].query_pseudo_session_trajectory_id.to_numpy()==assignment.trajectory_id.to_numpy()).all()
 for fold in [0,1,2]:
  held=assignment[assignment.fold_id==fold];groups=set(held.trajectory_id.astype(int));active=[i for i,q in enumerate(tr.query_pseudo_session_trajectory_id.astype(int)) if q not in groups]
  assert not set(active)&set(held.sample_id.astype(int))
  foldspec=dict(spec,fold=fold,active_train_sample_ids=active);cp=r/f'protocol/fold_{fold}.json';dump(cp,foldspec);out=r/f'runs/oof/fold_{fold}'
  run(f'fold_{fold}_training','train_sthgcn_formal.py',['--config',cp,'--training-config',r/'protocol/training.json','--output',out/'training'],out/'training/result.json')
  run(f'fold_{fold}_heldout','infer_sthgcn_full.py',['--config',cp,'--checkpoint',out/'training/checkpoint.pt','--fold',fold,'--output',out/'heldout.npz'],out/'heldout.npz')
 if a.stage=='oof':return
 run('base_test','infer_sthgcn_full.py',['--config',r/'protocol/base_fresh.json','--checkpoint',r/'runs/base_training/checkpoint.pt','--output',r/'runs/base_test.npz'],r/'runs/base_test.npz')
 run('mccr','fit_fresh_mccr.py',[],r/'runs/mccr/result.json')
 dump(r/'runs/STAGE.json',{'stage':'complete','status':'complete','metrics':str(r/'runs/mccr/result.json')})
 print('Metrics: '+str(r/'runs/mccr/result.json'))
if __name__=='__main__':
 import multiprocessing
 multiprocessing.freeze_support();main()
