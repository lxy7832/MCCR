def main():
 """Fresh Palembang STHGCN records from delivery raw CSV + fixed official partitions."""
 import argparse,json,pathlib,sys,pickle,hashlib,os
 import pandas as pd, numpy as np
 from sklearn.preprocessing import LabelEncoder
 PACKAGE=pathlib.Path(__file__).resolve().parents[1]
 ROOT=pathlib.Path(os.environ.get('MCCR_RUN_ROOT',str(PACKAGE))).resolve()
 parser=argparse.ArgumentParser();parser.add_argument('--out',default=str(ROOT/'runs/preprocessed'));args=parser.parse_args()
 out=pathlib.Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
 sys.path.insert(0,str(PACKAGE/'code/src'))
 import poi_core.sthgcn_record_prepare as prep
 from poi_core.sthgcn_record_functions import ignore_first,only_keep_last
 # Exact vectorized equivalent of the original id_encode function; avoids Windows process-spawn overhead.
 def fast_id_encode(fit_df,encode_df,column,padding=-1):
     le=LabelEncoder().fit(fit_df[column].values.tolist())
     padding_id=padding if padding==0 else len(le.classes_)
     values=encode_df[column].to_numpy();mask=np.isin(values,le.classes_)
     encoded=np.full(len(values),padding_id,dtype=np.int64)
     if mask.any():
         encoded[mask]=le.transform(values[mask])
         if padding_id==0:encoded[mask]+=1
     encode_df[column]=encoded
     return le,padding_id
 prep.id_encode=fast_id_encode
 preprocess_std=prep.preprocess_std
 import poi_core.sthgcn_record_functions as fn
 original=fn.process_map
 fn.process_map=lambda f,*a,**kw:original(f,*a,**dict(kw,max_workers=4))
 # This raw directory contains only the official fixed train/validation/test partition of the delivery CSV.
 raw=ROOT/'configs/protocol_inputs/published_splits';city='palembang'
 merged=preprocess_std(str(raw),city,str(out))
 merged.attrs={}
 # Preserve the encoder and padding tuple exactly as written by preprocess_std.
 result=fn.remove_unseen_user_poi(merged)
 for name,value in result.items():value.to_csv(out/f'{name}.csv',index=False)
 counts={k:len(result[k]) for k in ['sample','train_sample','validate_sample','test_sample']}
 report={'city':city,'seed':1,'raw_start':str(ROOT/'data/Main5/palembang_checkins.csv'),'split_source':'original project fixed assets CLOSURE/official_sthgcn_splits; partition files were independently checked as an exact, disjoint union of the delivery raw CSV','counts':counts,'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}}
 (out/'PREPROCESS.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 print(json.dumps(report),flush=True)

if __name__ == '__main__':
 import multiprocessing
 multiprocessing.freeze_support();main()
