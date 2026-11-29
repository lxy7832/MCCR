"""Full STHGCN forward for TEST or canonical held-out TRAIN queries."""
import argparse,json,pathlib,sys,types,os
import numpy as np,pandas as pd,torch,yaml
PACKAGE=pathlib.Path(__file__).resolve().parents[1]
R=pathlib.Path(os.environ.get('MCCR_RUN_ROOT',str(PACKAGE))).resolve()
sys.path[:0]=[str(PACKAGE/'code/src/sthgcn_runtime'),str(PACKAGE/'code/src')]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--output',required=True);ap.add_argument('--fold',type=int);a=ap.parse_args()
 from poi_core.io import safe_torch,sha
 spec=json.loads(pathlib.Path(a.config).read_text(encoding='utf8'));raw=yaml.safe_load(pathlib.Path(spec['resources']['source_config']).read_text(encoding='utf8'))
 raw['run_args'].update(seed=1,device='cuda:0',do_train=False,do_validate=False,do_test=True)
 cfg=types.SimpleNamespace(**{k:types.SimpleNamespace(**v) for k,v in raw.items()});cfg.model_args.sizes=list(map(int,cfg.model_args.sizes.split('-')))
 import utils
 utils.get_data_dir=lambda _:spec['resources']['data']
 from utils.sys_util import seed_torch
 from dataset import LBSNDataset
 from layer import NeighborSampler
 from model import STHGCN
 torch.set_num_threads(4);seed_torch(1);ds=LBSNDataset(cfg)
 for k in ['spatial_slots','num_user','num_poi','num_category','padding_poi_id','padding_user_id','padding_poi_category','padding_hour_id','padding_weekday_id']:setattr(cfg.dataset_args,k,getattr(ds,k))
 model=STHGCN(cfg).cuda();ck=safe_torch(a.checkpoint);assert list(ck['sizes'])==cfg.model_args.sizes;model.load_state_dict(ck['model_state_dict'],strict=True);model.eval()
 split='test' if a.fold is None else 'train'
 if a.fold is None:ids=ds.sample_idx_test
 else:
  assignment=pd.read_csv(R/'configs/protocol_inputs/protocol/OOF_CANONICAL_ASSIGNMENT.csv');ids=torch.as_tensor(assignment.loc[assignment.fold_id==a.fold,'sample_id'].to_numpy(np.int64))
 sampler=NeighborSampler(ds.x,ds.edge_index,ds.edge_attr,intra_jaccard_threshold=cfg.model_args.intra_jaccard_threshold,inter_jaccard_threshold=cfg.model_args.inter_jaccard_threshold,edge_t=ds.edge_t,edge_delta_t=ds.edge_delta_t,edge_type=ds.edge_type,sizes=cfg.model_args.sizes,sample_idx=ids,node_idx=getattr(ds,'node_idx_'+split),edge_delta_s=ds.edge_delta_s,max_time=getattr(ds,'max_time_'+split),label=getattr(ds,'label_'+split),batch_size=cfg.run_args.eval_batch_size,num_workers=cfg.run_args.num_workers,shuffle=False,pin_memory=True)
 ps=[];qs=[];ys=[]
 with torch.inference_mode():
  for row in sampler:
   qs.append(row.sample_idx.numpy());ys.append(row.y[:,0].numpy().astype(np.int64));model.eval_batch_size=len(row.sample_idx);row=row.to('cuda:0')
   logits,_=model(dict(x=row.x,edge_index=row.adjs_t,edge_attr=row.edge_attrs,split_index=int(row.adjs_t[1].storage.row().max()),delta_ts=row.edge_delta_ts,delta_ss=row.edge_delta_ss,edge_type=row.edge_types),label=row.y[:,0],mode='test');p=torch.softmax(logits,dim=1).cpu().numpy();assert np.isfinite(p).all();ps.append(p)
 q=np.concatenate(qs);ix=np.argsort(q);p=np.concatenate(ps)[ix];q=q[ix];y=np.concatenate(ys)[ix];assert np.array_equal(q,np.sort(ids.numpy()))
 out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,probabilities=p,sample_id=q,labels=y);tmp.replace(out)
 print(json.dumps(dict(stage='inference_complete',output=str(out),queries=len(q),strict_load=True,checkpoint_sha256=sha(a.checkpoint))),flush=True)
if __name__=='__main__':
 import multiprocessing
 multiprocessing.freeze_support();main()
