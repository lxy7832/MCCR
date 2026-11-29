import pathlib,hashlib,io,pickle,collections
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def safe_torch(p):
 import torch,numpy as np
 allowed=[torch.torch_version.TorchVersion,np.core.multiarray._reconstruct,np.core.multiarray.scalar,np.ndarray,np.dtype,type(np.dtype('float32')),type(np.dtype('float64')),type(np.dtype('int64')),type(np.dtype('uint32'))]
 try:
  from torch_geometric.data.data import Data,DataEdgeAttr,DataTensorAttr
  from torch_geometric.data.storage import GlobalStorage,NodeStorage,EdgeStorage
  allowed.extend([Data,DataEdgeAttr,DataTensorAttr,GlobalStorage,NodeStorage,EdgeStorage])
 except ImportError:pass
 with torch.serialization.safe_globals(allowed):return torch.load(p,map_location='cpu',weights_only=True)

def safe_pickle(p):
 import numpy as np,torch
 from sklearn.preprocessing import StandardScaler,LabelEncoder
 allowed={('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,('numpy.core.multiarray','scalar'):np.core.multiarray.scalar,('numpy.core.numeric','_frombuffer'):np.core.numeric._frombuffer,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('collections','OrderedDict'):collections.OrderedDict,('collections','Counter'):collections.Counter,('collections','defaultdict'):collections.defaultdict,('builtins','set'):set,('builtins','slice'):slice,('sklearn.preprocessing._data','StandardScaler'):StandardScaler,('sklearn.preprocessing._label','LabelEncoder'):LabelEncoder,('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,('torch.storage','_load_from_bytes'):lambda b:safe_torch(io.BytesIO(b))}
 for (module,name),value in list(allowed.items()):
  if module.startswith('numpy.core.'):
   allowed[(module.replace('numpy.core.','numpy._core.'),name)]=value
 class Restricted(pickle.Unpickler):
  def find_class(self,m,n):
   if (m,n) not in allowed:raise pickle.UnpicklingError('UNREVIEWED_GLOBAL:'+m+'.'+n)
   return allowed[m,n]
 with open(p,'rb') as f:return Restricted(f).load()

def load_probs(path):
 import numpy as np,zipfile
 path=pathlib.Path(path)
 with zipfile.ZipFile(path) as z:isnp=any(n.endswith('.npy') for n in z.namelist())
 obj=dict(np.load(path,allow_pickle=False)) if isnp else safe_torch(path)
 def arr(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
 key=next(k for k in ['probabilities','prob','probs'] if k in obj);p=arr(obj[key])
 ik=next(k for k in ['sample_id','sample_idx','qid'] if k in obj);ids=arr(obj[ik]).astype('int64')
 lk=next((k for k in ['labels','label'] if k in obj),None);labels=arr(obj[lk]).astype('int64') if lk else None
 order=np.argsort(ids,kind='stable');return p[order],ids[order],labels[order] if labels is not None else None
