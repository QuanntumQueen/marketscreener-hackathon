"""Обучение базовых моделей 14–15 декабря. Второй уровень и пороги 16 декабря."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from ms_stack import STACK, Net17, sequence, design, joblib, torch, threadpool_limits
from ms_net import nets17
from ms_feed import DATA

def train_net(name,w,y):
    torch.manual_seed(170+nets17.index(name))
    net=Net17(name)
    x=sequence(w)
    target=torch.tensor(y,dtype=torch.long)
    loss=torch.nn.CrossEntropyLoss(weight=len(y)/(3*torch.bincount(target).float()))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(4):
        if epoch==3: opt.param_groups[0]['lr']=.0005
        for ix in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            loss(net(x[ix]),target[ix]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    return net.eval()

def fit(x,w,ys,task,dev):
    trees=[]
    extra=list(range(124,134)) if task==0 else []
    groups=[list(range(a,b))+extra for a,b in [(0,35),(35,78),(78,124),(0,124)]]
    for labels in ys:
        for idx in groups:
            m=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,min_samples_leaf=30,
                l2_regularization=1,class_weight='balanced',random_state=17,early_stopping=False)
            m.fit(np.nan_to_num(x[:,idx]),labels)
            trees.append((idx,m))
    idx=groups[-1]
    z=np.nan_to_num(x[:,idx])
    y=ys[0]
    def lgb():
        return LGBMClassifier(n_estimators=60,num_leaves=15,random_state=17,verbosity=-1,n_jobs=2,force_col_wise=True)
    def learn(m,a,b):
        return m.fit(a,b,sample_weight=compute_sample_weight('balanced',b))
    for m in [CatBoostClassifier(iterations=60,depth=5,random_seed=17,thread_count=2,verbose=False,allow_writing_files=False),
              XGBClassifier(n_estimators=60,max_depth=4,random_state=17,n_jobs=2),lgb()]:
        trees.append((idx,learn(m,z,y)))
    mask=y!=1
    trees.append((idx,(learn(lgb(),z,mask.astype(int)),learn(lgb(),z[mask],(y[mask]==2).astype(int)))))
    nets=[]
    for name in nets17:
        print(task,name,flush=True)
        nets.append(train_net(name,w,y))
    bundle=dict(trees=trees,nets=nets)
    # Буфер учитывает все 64 входа и десять будущих минут.
    minute=dev['t']//60000%1440
    a=np.flatnonzero(minute+10<720)
    b=np.flatnonzero(minute-63>=720)
    rng=np.random.default_rng(42)
    a=np.sort(rng.choice(a,min(len(a),4000),replace=False))
    b=np.sort(rng.choice(b,min(len(b),4000),replace=False))
    assert len(a)>0 and len(b)>0
    k=np.r_[a,b]
    h=design(bundle,dev['x'][k],dev['w'][k])
    truth=dev['y'][0,:,task]
    meta=LogisticRegression(C=.1,max_iter=1500).fit(h[:len(a)],truth[a])
    p=meta.predict_proba(h[len(a):])
    def score(t):
        result=np.where((p[:,2]>p[:,0])&(p[:,2]>=t),1,np.where((p[:,0]>p[:,2])&(p[:,0]>=t),-1,0))
        return f1_score(truth[b],result,labels=[-1,0,1],average='macro',zero_division=0)
    threshold=max([i/100 for i in range(5,96)],key=score)
    print(task,len(a),len(b),threshold,score(threshold),flush=True)
    return dict(bundle,meta=meta,threshold=threshold,nmeta=len(a),nval=len(b))

if __name__=='__main__':
    data=[dict(np.load(DATA/f'split{i}.npz')) for i in (14,15,16)]
    x,w=[np.concatenate([d[k] for d in data[:2]]) for k in ('x','w')]
    y=np.concatenate([d['y'] for d in data[:2]],axis=1)+1
    with threadpool_limits(limits=2):
        bundles=[fit(x,w,y[:,:,j],j,data[2]) for j in (0,1)]
    STACK.parent.mkdir(exist_ok=True)
    joblib.dump(bundles,STACK,compress=2)
    print('OK',STACK.stat().st_size)
