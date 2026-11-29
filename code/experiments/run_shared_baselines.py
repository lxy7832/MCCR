"""Table 5 baselines using frozen OOF inputs; never selects parameters on TEST."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import argparse,json

def main():
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--baseline-config',type=Path,required=True)
 p.add_argument('--config',type=Path,required=True,help='paper_k20 config resolving external frozen assets')
 p.add_argument('--city',required=True);p.add_argument('--seed',type=int,required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 import numpy as np
 from mccr_training.config import load_config
 from mccr_training.evaluation import prepare_asset,build_loo_cache,train_rows,test_rows,load_city_learning_rates
 from mccr_training.scorer import fit_linear,fit_logistic,score_rows
 from mccr_training.rerank import rerank_candidates
 from poi_core.metrics import metrics_from_order
 b=json.loads(a.baseline_config.read_text());cfg=load_config(a.config)
 assert b['k']==20 and a.seed in cfg.teacher_seeds
 asset=prepare_asset(cfg,a.city);loo=build_loo_cache(asset)
 x,c,y=train_rows(asset,cfg,a.seed,20,loo);prob,tx,tc,ty=test_rows(asset,cfg,a.seed,20)
 name=b['model'];par=b['parameters']
 if name=='LambdaMART':
  from lightgbm import LGBMRanker
  good=[i for i,v in enumerate(c) if np.any(v==y[i])]
  model=LGBMRanker(**par,random_state=cfg.ranker_seed)
  model.fit(np.vstack([x[i] for i in good]),np.concatenate([c[i]==y[i] for i in good]).astype(int),group=[len(x[i]) for i in good])
  scores=np.stack([model.predict(row) for row in tx])
 else:
  if name=='LogisticPointwise':fit=fit_logistic(x,c,y,par['C'])
  else:
   if name=='AdditiveFusion':
    cols=par['columns'];x=[row[:,cols] for row in x];tx=[row[:,cols] for row in tx];lr=par['learning_rate']
   elif name=='LinearDirect':lr=load_city_learning_rates(cfg)[a.city]
   else:raise ValueError(name)
   fit=fit_linear(x,c,y,lr,cfg.ranker_seed,cfg.epochs,cfg.weight_decay)
  scores=score_rows(fit,tx)
 order=rerank_candidates(prob,tc,scores)
 result=dict(model=name,city=a.city,seed=a.seed,k=20,queries=len(ty),metrics=metrics_from_order(order,ty),statistical_scope='single frozen backbone seed; TEST evaluation only',protocol=b,config=str(cfg.path),kind='new_validation_run_not_historical_paper_result')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
