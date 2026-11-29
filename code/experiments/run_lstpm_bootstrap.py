"""Replay original formal protocol on external read-only assets. Outputs are separate."""
import argparse,os,runpy,sys
from pathlib import Path
def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--source-project',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();source=a.source_project.resolve();out=a.output.resolve()
 if source==out or source in out.parents:raise ValueError('Output must be outside original project')
 os.environ['MCCR_SOURCE_PROJECT']=str(source);os.environ['MCCR_REPLAY_OUTPUT']=str(out)
 sys.dont_write_bytecode=True
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reproduction'))
 runpy.run_path(str(Path(__file__).resolve().parents[1]/'reproduction'/'lstpm_bootstrap_historical.py'),run_name='__main__')
 import csv,json
 rows=list(csv.DictReader((out/'cross_model_bootstrap_results.csv').open(encoding='utf-8-sig')))
 result=dict(bootstrap_seed=42,replicates=10000,statistical_scope='paired query draws conditional on fixed trained models; Main5 equal city weight',records=rows)
 (out/'lstpm_bootstrap_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
