from common import *
import torch,time,psutil,inspect,ast,textwrap,subprocess,traceback,pandas as pd
from mccr_training.config import load_config
from mccr_training.evaluation import prepare_asset,test_rows,CONTEXT_GROUPS
from mccr_training.context import build_query_context
from mccr_training.scorer import FittedScorer,MLPDirect,score_rows
from poi_core.io import safe_torch,safe_pickle
from poi_core.features import candidate_representation
import poi_core.context as ctx
guard('online_efficiency',20_000_000,True)
assert torch.cuda.is_available();torch.set_num_threads(3)
proc=psutil.Process();rss0=proc.memory_info().rss;torch.cuda.reset_peak_memory_stats()
cfg=load_config(CODE/'configs/paper_k20.yaml');start=time.perf_counter();a=prepare_asset(cfg,'nyc');offline=time.perf_counter()-start
p,te,ce,y=test_rows(a,cfg,1,20);contexts=build_query_context(pd.read_csv(a['asset'].data_dir/'test_sample.csv'),a['asset'].sample,np.arange(len(y)),city='nyc')
r=branch('nyc',1)['resolved'];net=MLPDirect(16).cuda();net.load_state_dict(safe_torch(r['scorer'])['state_dict'],strict=True);fitted=FittedScorer(net.eval(),safe_pickle(r['scaler']),torch.device('cuda'),'MLPDirect')
measurements=[]
def record(name,times,**kw):
 measurements.append(dict(stage=name,observations=len(times),mean_ms=float(np.mean(times)*1000),p50_ms=float(np.quantile(times,.5)*1000),p95_ms=float(np.quantile(times,.95)*1000),queries_per_second=float(1/np.mean(times)),**kw))
stages={k:[] for k in ['TopK_full_stable_sort','Context15','Scorer_with_scaler_transfer','Rerank_TopK','Total_online_rerank']}
for i in range(10):score_rows(fitted,[te[i]])
for rep in range(3):
 for i in range(len(y)):
  torch.cuda.synchronize();begin=time.perf_counter();c=np.argsort(-p[i],kind='stable')[:20];t1=time.perf_counter()
  features=ctx.compact_context(c,contexts[i],a['stats']);x=candidate_representation(p[i],c,features);t2=time.perf_counter()
  s=score_rows(fitted,[x])[0];torch.cuda.synchronize();t3=time.perf_counter();order=c[np.argsort(-s,kind='stable')];t4=time.perf_counter()
  for key,value in zip(stages,[t1-begin,t2-t1,t3-t2,t4-t3,t4-begin]):stages[key].append(value)
for key,times in stages.items():record(key,times,model='MCCR',device='RTX5070 CUDA',scope='actual per-query timings, 3 passes over 1347 frozen-probability queries; excludes frozen backbone and offline stats setup')

csvout(OUT/'online_efficiency_results.csv',measurements)
raw=np.asarray(stages['Total_online_rerank'])*1000
import platform
result=dict(kind='new_measurement_not_historical_paper_result',mean_ms=float(raw.mean()),p50_ms=float(np.quantile(raw,.5)),p95_ms=float(np.quantile(raw,.95)),std_ms=float(raw.std()),observations=len(raw),warmup=10,passes=3,batch_size=1,city='nyc',seed=1,k=20,torch=torch.__version__,device=torch.cuda.get_device_name(),platform=platform.platform(),cpu=platform.processor(),cpu_count=psutil.cpu_count(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),scope='topK sorting + Context15 + scaler/transfer/scorer + candidate rerank; excludes backbone and offline setup',paper_comparison=dict(mean_ms=1.163,p95_ms=1.500,mean_difference_ms=float(raw.mean()-1.163),p95_difference_ms=float(np.quantile(raw,.95)-1.500)))
result['environment']=dict(cpu=platform.processor() or None,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),pytorch=torch.__version__,operating_system=platform.platform(),source='captured in the same measurement process')
dump(OUT/'latency_results.json',result)
