"""Unified research CLI. Stages include their required predecessors."""
import argparse,pathlib,sys,subprocess
ROOT=pathlib.Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--backbone',choices=['sthgcn','lstpm'],default='sthgcn');p.add_argument('--city',default='palembang');p.add_argument('--seed',type=int);p.add_argument('--k',type=int,default=20);p.add_argument('--stage',choices=['all','preprocess','base','oof','mccr','evaluate'],default='all');p.add_argument('--raw',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 if a.city.lower()!='palembang' or a.k!=20:p.error('The complete raw-data pipelines currently bind Palembang K=20; other research entry points and configurations remain in code/.')
 seed=(1 if a.backbone=='sthgcn' else 0) if a.seed is None else a.seed
 if seed!=(1 if a.backbone=='sthgcn' else 0):p.error('Use the bundled formal STHGCN seed1 or LSTPM seed0 protocol; custom protocols require explicit configuration.')
 if a.backbone=='sthgcn':
  from experiments.sthgcn import main as run
  sys.argv=[sys.argv[0],'--stage',a.stage]
  if a.raw:sys.argv+=['--raw',str(a.raw.resolve())]
  if a.output:sys.argv+=['--output',str(a.output.resolve())]
  if a.check_only:sys.argv+=['--check-only']
  run()
 else:
  if a.check_only:
   sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/src')]
   import train_lstpm,run_lstpm,main5_formal_method
   import json
   c=json.loads((ROOT/'code/configs/palembang_seed0_formal.json').read_text());assert c['seed']==0
   print('LSTPM imports and formal configuration loaded; training not started.');return
  if a.output is None:p.error('--output required')
  subprocess.run([sys.executable,str(ROOT/'code/run_palembang_formal.py'),'--raw',str((a.raw or ROOT/'data/Main5/palembang_checkins.csv').resolve()),'--output',str(a.output.resolve()),'--stage',a.stage],check=True)
if __name__=='__main__':main()
