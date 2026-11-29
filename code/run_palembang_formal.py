"""One formal Palembang LSTPM seed0 experiment, starting from upstream CSV."""
import argparse,pathlib,sys,subprocess,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--output',required=True);p.add_argument('--stage',choices=['all','preprocess','base','oof','mccr','evaluate'],default='all');a=p.parse_args()
code=pathlib.Path(__file__).resolve().parent;v=pathlib.Path(a.output).resolve();v.mkdir(parents=True,exist_ok=True)
def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True)
config=code/'configs/palembang_seed0_formal.json'
if not (v/'fresh_records/data.pkl').exists():run(code/'prepare_main5_raw.py','--city','palembang','--raw',pathlib.Path(a.raw).resolve(),'--config',config,'--output',v/'fresh_records')
if a.stage=='preprocess':raise SystemExit(0)
spec=json.loads(config.read_text());spec['resources']={'data':str(v/'fresh_records/data.pkl')};spec['sha256']={'data':hashlib.sha256((v/'fresh_records/data.pkl').read_bytes()).hexdigest()};config=v/'formal_config.json';config.write_text(json.dumps(spec))
if not (v/'base_training/checkpoint.pt').exists():run(code/'train_lstpm.py','--config',config,'--training-config',code/'configs/formal_training.json','--output',v/'base_training')
if a.stage=='base':raise SystemExit(0)
if not (v/'formal_oof/oof_predictions.npz').exists():run(code/'build_lstpm_main5_formal_oof.py','--config',config,'--training-config',code/'configs/formal_training.json','--output',v/'formal_oof')
if a.stage=='oof':raise SystemExit(0)
if not (v/'results/FULL_METRICS.json').exists():run(code/'run_main5_fresh_downstream.py',v)
