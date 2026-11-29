import numpy as np
import pandas as pd
def require(value,message):
 if not value:raise ValueError(message)

def tables(d):
 sample=[]
 for e in d['events'].values():
  sample.append({'check_ins_id':e['id'],'PoiId':e['poi'],'UserId':e['user'],'PoiCategoryId':e['category'],'Latitude':e['latitude'],'Longitude':e['longitude'],'UTCTimeOffsetEpoch':e['epoch'],'UTCTimeOffsetHour':e['hour'],'UTCTimeOffsetWeekday':e['weekday']})
 sdf=pd.DataFrame(sample);byid=sdf.set_index('check_ins_id');rows=[]
 for q in d['records']['train']:
  r=byid.loc[q['target_event']].to_dict();r['check_ins_id']=q['target_event'];r['query_pseudo_session_trajectory_id']=q['group'];rows.append(r)
 train=pd.DataFrame(rows).drop(columns=['UTCTimeOffsetHour','UTCTimeOffsetWeekday'])
 for k in ['check_ins_id','PoiId','UserId','PoiCategoryId','query_pseudo_session_trajectory_id','UTCTimeOffsetEpoch']:train[k]=train[k].astype('int64')
 return train,sdf

def context(d,q):
 es=[d['events'][i] for i in q['events']];require(len(es)>0,'empty observed prefix')
 return {'user':es[-1]['user'],'last_poi':es[-1]['poi'],'visible_pois':np.array([e['poi'] for e in es]),'visible_categories':np.array([e['category'] for e in es]),'time_slot':es[-1]['hour'],'weekday':es[-1]['weekday'],'trajectory_group':q['group']}


def observed_contexts(df,sample,ids):
 groups={int(k):g.sort_values(['pseudo_session_trajectory_rank','UTCTimeOffsetEpoch','check_ins_id']) for k,g in sample.groupby('pseudo_session_trajectory_id',sort=False)}
 meta=sample.set_index('check_ins_id',verify_integrity=True);out=[None]*len(df)
 for sid in ids:
  sid=int(sid);q=df.iloc[sid];m=meta.loc[q.check_ins_id];g=groups[int(m.pseudo_session_trajectory_id)]
  prefix=g.loc[(g.pseudo_session_trajectory_rank<int(m.pseudo_session_trajectory_rank))&(g.UTCTimeOffsetEpoch<=int(q.UTCTimeOffsetEpoch))]
  require(len(prefix)>0,'empty observed prefix')
  last=prefix.iloc[-1]
  out[sid]=dict(user=int(q.UserId),last_poi=int(last.PoiId),visible_pois=prefix.PoiId.to_numpy(int),visible_categories=prefix.PoiCategoryId.fillna(-1).to_numpy(int),time_slot=int(last.UTCTimeOffsetHour),weekday=int(last.UTCTimeOffsetWeekday),trajectory_group=int(q.query_pseudo_session_trajectory_id))
 return out
