"""Декабрьская версия. Все компоненты загружаются с диска."""
import warnings
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from ms_engine import Engine, ROOT
from ms_prepare import matrix
from ms_net import Net17,torch

STACK=ROOT/'artifacts'/'dec20.joblib'
torch.set_num_threads(2)

def sequence(w):
    x=w.copy().astype(float)
    x[:,:,0]=np.arcsinh(x[:,:,0])
    x[:,:,1:5]=np.clip(500*(np.log(x[:,:,1:5])-np.log(x[:,-1:,4:5])),-12,12)
    z=np.log1p(x[:,:,5])
    x[:,:,5]=np.clip(z-z.mean(1,keepdims=True),-8,8)
    return torch.tensor(x,dtype=torch.float32)

def design(bundle,x,w):
    features=[]
    with torch.inference_mode(),threadpool_limits(limits=2),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='X does not have valid feature names')
        for idx,m in bundle['trees']:
            z=np.nan_to_num(x[:,idx])
            if isinstance(m,tuple):
                move=m[0].predict_proba(z)[:,1]
                up=m[1].predict_proba(z)[:,1]
                p=np.column_stack([move*(1-up),1-move,move*up])
            else: p=m.predict_proba(z)
            features.append(p)
        seq=sequence(w)
        for net in bundle['nets']:
            net.eval()
            features.append(torch.cat([net(b).softmax(1) for b in seq.split(256)]).numpy())
    assert len(features)==20
    return np.log(np.column_stack(features).clip(1e-6,1))

class Stack(Engine):
    version='ms-dec20-202612-v1'
    schema='ms-window-124-134-v1'
    def __init__(self,path=STACK):
        self.bundles=joblib.load(path)
        self.event_threshold=self.bundles[0]['threshold']
        self.d=dict(enter=self.bundles[1]['threshold'],hold=self.bundles[1]['threshold'])
        self.last={}

    def scores(self,windows,times):
        w=np.asarray(windows,dtype=float)
        x=matrix(w,times)
        return tuple(b['meta'].predict_proba(design(b,x,w)) for b in self.bundles)
