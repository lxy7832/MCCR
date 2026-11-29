"""Run fresh Base export and recovered formal MCCR stages after completed OOF."""
import pathlib,sys,json,pickle,numpy as np
r=pathlib.Path(__file__).resolve().parents[1];v=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else r/'verification'
sys.path.insert(0,str(r/'code'))
from run_lstpm import main as infer
import main5_formal_method as method
method.E=v;method.CK=v/'base_training/checkpoint.pt'
method.LIMITATIONS=['Main5 historical all-split Base time similarity retained; regional coordinates retained.']
(v/'results').mkdir(exist_ok=True)
with (v/'fresh_records/data.pkl').open('rb') as f:d=pickle.load(f)
method.dump(v/'data.pkl',d)
# Original TEST loader shuffles using CPU RNG after complete training.
# Reconstruct only RNG draws: model initialization, then TRAIN/VAL DataLoader permutations.
# LSTPM forward has no active dropout or random sampling.
import torch,random
from poi_core.lstpm import LSTPM
spec0=json.loads((v/'formal_config.json').read_text()) if (v/'formal_config.json').exists() else json.loads((r/'code/configs/palembang_seed0_formal.json').read_text())
seed=int(spec0['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
tmp=LSTPM(dict(spec0['model_config'],device=torch.device('cuda:0')),d['feature']).cuda();del tmp
for _ in json.loads((v/'base_training/epochs.json').read_text()):
 for split0 in ['train','val']:
  for _batch in torch.utils.data.DataLoader(range(len(d['records'][split0])),batch_size=20,shuffle=True,num_workers=0):pass
reconstructed_rng=torch.get_rng_state()
if (v/'base_training/test_rng.pt').exists():
 saved_rng=torch.load(v/'base_training/test_rng.pt',map_location='cpu',weights_only=False);assert torch.equal(saved_rng,reconstructed_rng),'RNG reconstruction differs from actual training state'
torch.save(reconstructed_rng,v/'fresh_test_rng.pt')

for split in ['val','test']:
 spec=json.loads((v/'formal_config.json').read_text()) if (v/'formal_config.json').exists() else json.loads((r/'code/configs/palembang_seed0_formal.json').read_text())
 spec['evaluation_split']=split;spec['resources']={'data':str(v/'fresh_records/data.pkl'),'checkpoint':str(v/'base_training/checkpoint.pt')};spec['sha256']={}
 if split=='test':spec['resources']['test_rng']=str(v/'fresh_test_rng.pt')
 cp=v/(split+'_inference_config.json');cp.write_text(json.dumps(spec))
 prob,ids,y,result=infer(cp,v/('fresh_'+split+'_inference'),return_prediction=True)
 expected=np.array([q['qid'] for q in d['records'][split]])
 assert np.array_equal(ids,expected)
 np.savez(v/'results'/('baseline_'+split+'.npz'),prob=prob,qid=ids,labels=y)
 if split=='test':method.atomic(v/'results/BASELINE_AUDIT.json',dict(test_queries=len(y),top1_hits=int(round(result['metrics']['Recall@1']*len(y)))))
with np.load(v/'formal_oof/oof_predictions.npz') as z:
 expected=np.array([q['qid'] for q in d['records']['train']]);assert np.array_equal(z['qid'],expected)
 np.savez(v/'results/oof_train.npz',prob=z['probabilities'],qid=z['qid'],labels=z['labels'])
method.context_features();method.mccr_fit();method.test_evaluate()
with np.load(v/'results/FINAL_FULL_RANKS.npz') as z:
 y=np.array([q['trace'][6] for q in d['records']['test']])
 metrics={}
 for name,key in [('base','base_order'),('mccr','mccr_order')]:
  order=z[key];ranks=np.argmax(order==y[:,None],axis=1)+1
  assert np.all(order[np.arange(len(y)),ranks-1]==y)
  metrics[name]={**{'Recall@'+str(k):float(np.mean(ranks<=k)) for k in [1,5,10,20]},**{'NDCG@'+str(k):float(np.mean(np.where(ranks<=k,1/np.log2(ranks+1),0))) for k in [1,5,10,20]},'MRR':float(np.mean(1/ranks))}
 method.atomic(v/'results/FULL_METRICS.json',metrics)
print('Fresh full training and MCCR chain complete; historical cross-validation and final packaging remain required',flush=True)
