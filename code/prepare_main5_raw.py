"""Rebuild Main5 inputs from raw CSV using original converter and encoder."""
import pathlib,sys,argparse,os,json,pickle,runpy,shutil,warnings
p=argparse.ArgumentParser();p.add_argument('--city',required=True,choices=['palembang','sydney','tokyo','tangerang','melbourne']);p.add_argument('--raw',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
code=pathlib.Path(__file__).resolve().parent;out=pathlib.Path(a.output).resolve();assert not out.exists() or not any(out.iterdir()), 'Output must be new or empty';out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(code/'vendor/libcity_upstream'));sys.path.insert(0,str(code/'src'))
import numpy,sklearn
assert numpy.__version__=='1.26.4' and sklearn.__version__=='1.5.2','Formal fold generation requires locked NumPy and sklearn'
raw=pathlib.Path(a.raw).resolve();cfg=json.loads(pathlib.Path(a.config).resolve().read_text(encoding='utf-8-sig'))['model_config']
stage=out/'upstream_input'/a.city;stage.mkdir(parents=True);shutil.copy2(raw,stage/raw.name)
warnings.filterwarnings('ignore',category=FutureWarning)
runpy.run_path(str(code/'vendor/libcity_upstream/convert_std.py'))['create_dyna'](a.city,stage.parent,out/'raw_data')
os.chdir(out)
from libcity.data.dataset.trajectory_dataset import TrajectoryDataset
loader=TrajectoryDataset(cfg);tr,va,te=loader.get_data()
counts={'train_samples':len(tr.dataset),'validation_samples':len(va.dataset),'test_samples':len(te.dataset)}
(out/'counts.json').write_text(json.dumps(counts))
from poi_core.lstpm_main5_prepare import build
from poi_core.lstpm_melbourne_prepare import build as melbourne_build
resources=dict(raw_checkins=raw,encoded_cache=out/'libcity/cache/dataset_cache',counts=out/'counts.json')
emitted=melbourne_build(resources,out) if a.city=='melbourne' else build(a.city,resources,out)
for name,value in emitted.items():
 dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True)
 if name.endswith('.pkl'):
  with dest.open('wb') as stream:pickle.dump(value,stream,protocol=4)
 else:dest.write_text(json.dumps(value,indent=2),encoding='utf8')
print(json.dumps(counts),flush=True)
