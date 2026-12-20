"""Экспериментальная версия. Не перезаписывает рабочие веса."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from ms_v2_data import make_x,DIR
from ms_feed import ROOT

FILE=ROOT/'artifacts'/'candidate-v2.joblib'
def read(key):return pd.read_pickle(DIR/(key+'.pkl')),np.load(DIR/(key+'.npy'))
def cm(y,p):
    return np.bincount((y+1)*3+p+1,minlength=9).reshape(3,3)
def stats(y,p):
    a=cm(np.asarray(y,int),np.asarray(p,int))
    hit=int(a[0,0]+a[2,2])
    n=int(a[:,[0,2]].sum())
    actual=int(a[[0,2]].sum())
    return dict(f1=float(np.mean(2*a.diagonal()/np.maximum(1,a.sum(0)+a.sum(1)))),signals=n,hits=hit,actual=actual,
        precision=hit/max(n,1),recall=hit/max(actual,1),matrix=a.tolist())
def side(p,cut,liquid):
    return np.where((np.maximum(p[:,0],p[:,2])>=cut)&liquid,np.sign(p[:,2]-p[:,0]),0).astype(int)
def tune(y,p,liquid):
    s=np.maximum(p[:,0],p[:,2])
    best=(-1,0)
    for t in np.unique(np.quantile(s,np.linspace(0,1,201))):
        if t<=0:continue
        best=max(best,(stats(y,side(p,t,liquid))['f1'],float(t)))
    return best[1]
def meta(probs):
    z=np.column_stack([probs[k] for k in ['h3','h5','h10','h15','state','joint']])
    return np.column_stack([z,np.log(np.clip(z,1e-8,1)),z[:,[0,2]]*z[:,[12,14]]])
def predict(models,x):
    return {k:m.booster_.predict(x,num_threads=4) for k,m in models.items()}
def fit():
    train,x=read('fit')
    models={}
    for k in ['h3','h5','h10','h15','state','joint']:
        clf=LGBMClassifier(n_estimators=90,learning_rate=.065,num_leaves=19,min_child_samples=250,
             random_state=18,verbosity=-1,n_jobs=5,reg_lambda=4,force_col_wise=True,deterministic=True)
        models[k]=clf.fit(x,train[k].values)
        assert list(clf.classes_)==[-1,0,1]
        print('fit',k,flush=True)
    mid,mx=read('meta')
    valid,vx=read('valid')
    assert train.t.max()+16*60000<=mid.t.min()-63*60000 and mid.t.max()+16*60000<=valid.t.min()-63*60000
    with threadpool_limits(limits=4):
        stack=LogisticRegression(C=.25,max_iter=1500).fit(meta(predict(models,mx)),mid.joint)
    assert stack.n_iter_.max()<1500
    p=predict(models,vx)
    p['stack']=stack.predict_proba(meta(p))
    mask=valid.liquid.values
    cut={};results={};pred={}
    for k,v in p.items():
        y=valid['joint' if k=='stack' else k].values
        cut[k]=tune(y,v,mask)
        pred[k]=side(v,cut[k],mask)
        results[k]=stats(y,pred[k])
    pred['rule']=np.where(pred['h3']==pred['state'],pred['h3'],0)
    results['rule']=stats(valid.joint,pred['rule'])
    selected=max(['joint','stack','rule'],key=lambda k:results[k]['f1'])
    ranks={}
    for k in p:
        v=np.maximum(p[k][:,0],p[k][:,2])
        ranks[k]=np.sort(v[pred[k]!=0])
    artifact=dict(models=models,stack=stack,cut=cut,selected=selected,ranks=ranks,version='ms-candidate-2')
    joblib.dump(artifact,FILE,compress=3)
    lock=dict(sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),selected=selected,thresholds=cut,validation=results)
    (DIR/'frozen.json').write_text(json.dumps(lock,indent=2))
    print(selected,cut,{k:round(v['f1'],4) for k,v in results.items()})
def infer(art,x,liquid):
    p=predict(art['models'],x)
    p['stack']=art['stack'].predict_proba(meta(p))
    pred={k:side(v,art['cut'][k],liquid) for k,v in p.items()}
    pred['rule']=np.where(pred['h3']==pred['state'],pred['h3'],0)
    return p,pred
def score_window(window,t,art):
    w=np.asarray(window,dtype=float)
    if w.shape!=(64,6) or not np.isfinite(w).all():raise ValueError('bad window')
    p,pred=infer(art,make_x(w[None],np.array([t])),np.array([w[-1,5]>0]))
    k=art['selected']
    a=int(pred[k][0])
    def info(key):
        v=p[key][0]
        s=int(pred[key][0])
        score=float(v[s+1])
        ref=art['ranks'][key]
        return dict(side=s,class_score=score,percentile=float(np.searchsorted(ref,score)/len(ref)) if s and len(ref) else None)
    return dict(version=art['version'],turn=info('h3'),state=info('state'),signal=a,method=k,
                decision=info(k) if k!='rule' else None)
if __name__=='__main__':fit()
