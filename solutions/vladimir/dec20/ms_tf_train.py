"""Эксперимент по сопоставимым календарным периодам. Независимые от минутных ансамблей модели."""
from collections import defaultdict
import hashlib,json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score,confusion_matrix,classification_report
from ms_tf import STEPS,SCHEMA,HISTORY,HORIZON,aggregate,vectors,INPUT_COLUMNS,MIN,ROOT,threadpool_limits
from ms_feed import DATA

def utc(day):
    return int(pd.Timestamp(day,tz='UTC').value//1000000)

START,CUT,STOP=map(utc,['2026-09-14','2026-10-02','2026-10-16'])
LABELS=[-1,0,1]

def sample(g,width,tf):
    length,horizon=HISTORY[tf],HORIZON[tf]
    arr=g[INPUT_COLUMNS].to_numpy(dtype=float)
    t=g.timestamp.to_numpy()
    idx=np.arange(length-1,len(t)-horizon)
    if not len(idx): return None
    idx=idx[t[idx+horizon]-t[idx-length+1]==(length+horizon-1)*width]
    if not len(idx):return None
    x=np.log(arr[:,4])
    sigma=pd.Series(x).diff().rolling(length-1).std().to_numpy()[idx]
    left=x[idx[:,None]-np.arange(1,4)]
    right=x[idx[:,None]+np.arange(1,4)]
    val=x[idx]
    limit=.65*sigma*np.sqrt(3)
    up=(val<=left.min(1))&(val<right.min(1))&(np.minimum(left.max(1),right.max(1))-val>=limit)
    down=(val>=left.max(1))&(val>right.max(1))&(val-np.maximum(left.min(1),right.min(1))>=limit)
    event=up.astype(int)-down.astype(int)
    last=-10**15
    for j in np.flatnonzero(event):
        if t[idx[j]]-last<4*width:event[j]=0
        else:last=t[idx[j]]
    r=x[idx[:,None]+np.arange(1,horizon+1)]-val[:,None]
    state=np.where((abs(r[:,-1])>sigma*np.sqrt(horizon))&((r*r[:,[-1]]>0).sum(1)>=int(np.ceil(horizon*.66))),np.sign(r[:,-1]),0).astype(int)
    selected=pd.Series(arr[:,5]==0).rolling(length).sum().to_numpy()[idx]<=length//2
    idx=idx[selected]
    if not len(idx):return None
    features=np.vstack([vectors(arr[z[:,None]+np.arange(1-length,1)]) for z in np.array_split(idx,(len(idx)+1023)//1024)])
    rule=np.zeros((len(idx),2),dtype=int)
    rule[:,1]=np.sign(x[idx]-x[idx-horizon])
    # Правило разворота использует только последние четыре цены.
    rule[:,0]=(x[idx]<left[selected].min(1)).astype(int)-(x[idx]>left[selected].max(1)).astype(int)
    target=np.column_stack([event[selected],state[selected]])
    return features,target,rule,t[idx]

def assess(y,p,t,s,width):
    new=(np.diff(t)!=width)|(s[1:]!=s[:-1])
    edges=np.r_[0,np.flatnonzero(new|(np.diff(y)!=0))+1,len(y)]
    delays=[]
    missed=0
    for a,b in zip(edges,edges[1:]):
        if not y[a]: continue
        hits=np.flatnonzero(p[a:b]==y[a])
        if len(hits):delays.append(int(hits[0]))
        else:missed+=1
    return dict(macro_f1=f1_score(y,p,labels=LABELS,average='macro',zero_division=0),
        classes=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0),
        matrix=confusion_matrix(y,p,labels=LABELS).tolist(),
        false=int(((p!=0)&(p!=y)).sum()),signals=int((p!=0).sum()),
        median_lag_minutes=float(np.median(delays)*width/MIN) if delays else None,
        missed_runs=missed,matched_runs=len(delays))

def run():
    src=DATA/'tf_source'
    files=sorted(src.glob('*.csv'))
    groups=defaultdict(list)
    for p in files: groups[p.stem.split('_',1)[1]].append(p)
    assert len(groups)==16 and any(p.name.startswith('2026-10-15') for p in files)
    data={}
    for s,paths in groups.items():
        f=pd.concat([pd.read_csv(p,dtype={'symbol':str},keep_default_na=False) for p in paths],ignore_index=True)
        assert f.symbol.eq(s).all()
        data[s]=f
    report=dict(start=START,cut=CUT,stop=STOP,files=len(files),symbols=len(data),rows=sum(map(len,data.values())),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},intervals={})
    art=dict(schema=SCHEMA,steps=STEPS,history=HISTORY,horizon=HORIZON,models={},version='ms-tf-utc-v1')
    for tf,minutes in STEPS.items():
        width=minutes*MIN
        parts=[[],[]]
        summary=report['intervals'][tf]=dict(minutes=minutes,history=HISTORY[tf],horizon=HORIZON[tf],complete=0,incomplete=0,duplicates=0,missing=0,per_symbol={})
        for s,f in data.items():
            raw=aggregate(f,minutes,STOP)
            summary['duplicates']+=int((raw.n-raw.unique).sum())
            summary['incomplete']+=int((~raw.complete).sum())
            summary['missing']+=int((STOP-START)//width-len(raw))
            g=raw[raw.complete].copy()
            summary['complete']+=len(g)
            summary['per_symbol'][s]=dict(n=len(g),sha256=hashlib.sha256(pd.util.hash_pandas_object(g,index=False).values.tobytes()).hexdigest())
            for j,(a,b) in enumerate([(START,CUT),(CUT,STOP)]):
                item=sample(g[(g.timestamp>=a)&(g.closed<=b)],width,tf)
                if item is not None:
                    parts[j].append((*item,np.repeat(s,len(item[0]))))
        summary['train'],summary['test']=[sum(len(x[0]) for x in part) for part in parts]
        print(tf,summary['train'],summary['test'],flush=True)
        if not all(parts):
            summary['status']='INSUFFICIENT_WINDOWS'
            continue
        (x,y,_,_,_),(z,truth,rule,t,s)=[tuple(np.concatenate(k) for k in zip(*part)) for part in parts]
        independent=0
        last={}
        for sym,stamp in zip(s,t):
            if stamp>=last.get(sym,0)+(HISTORY[tf]+HORIZON[tf])*width:
                independent+=1
                last[sym]=stamp
        summary['nonoverlap']=independent
        take=np.random.default_rng(42).choice(len(x),min(len(x),25000),replace=False)
        summary['used']=len(take)
        if any(len(np.unique(y[take,k]))!=3 for k in range(2)):
            summary['status']='MISSING_CLASS'
            continue
        models=[]
        for k,name in enumerate(['turn','state']):
            model=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,min_samples_leaf=4 if tf=="1D" else 15,
                random_state=42,early_stopping=False,class_weight='balanced',l2_regularization=1)
            model.fit(x[take],y[take,k])
            pred=model.predict(z)
            models.append(model)
            summary[name]={tag:assess(truth[:,k],p,t,s,width) for tag,p in
                [('model',pred),('rule',rule[:,k]),('neutral',np.zeros(len(z),int))]}
        art['models'][tf]=models
        summary['status']='EVALUATED'
    joblib.dump(art,ROOT/'artifacts/tf.joblib',compress=2)
    (ROOT/'tf_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(2): run()
