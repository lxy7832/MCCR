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
 runpy.run_path(str(Path(__file__).resolve().parents[1]/'reproduction'/'latency_historical.py'),run_name='__main__')
if __name__=='__main__':main()
