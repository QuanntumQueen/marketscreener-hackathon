"""Сравнение на одинаковых окнах. Порядок классов −1, 0, +1."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from ms_feed import DATA
from ms_stack import Stack,design
from ms_engine import MIN,choice

def metrics(df,truth,pred):
    a=df[truth].to_numpy()
    b=df[pred].to_numpy()
    fresh=(df.symbol.ne(df.symbol.shift())|df.t.diff().ne(MIN)).to_numpy()
    changed=(~fresh)&(b!=np.roll(b,1))
    false=changed&(a==np.roll(a,1))
    start=np.flatnonzero(fresh|changed)
    durations=np.diff(np.r_[start,len(b)])
    lags=[]
    missed=0
    starts=np.flatnonzero(fresh|(a!=np.roll(a,1)))
    for i,j in zip(starts,np.r_[starts[1:],len(a)]):
        if not a[i]: continue
        hit=np.flatnonzero(b[i:j]==a[i])
        if len(hit): lags.append(int(hit[0]))
        else: missed+=1
    return dict(classes=classification_report(a,b,labels=[-1,0,1],output_dict=True,zero_division=0),
        confusion=confusion_matrix(a,b,labels=[-1,0,1]).tolist(),
        mean_duration_min=float(durations.mean()),switches=int(changed.sum()),
        false_switches=int(false.sum()),false_per_1000=float(false.mean()*1000),
        matched_runs=len(lags),missed_runs=missed,
        median_lag_min=float(np.median(lags)) if lags else None)

def simulate(df):
    until={}
    returns=[]
    for r in df.itertuples():
        if r.stack_turn and r.stack_turn==r.stack_state and r.t>=until.get(r.symbol,0) and pd.notna(r.trade):
            returns.append(r.stack_turn*r.trade-.0012)
            until[r.symbol]=r.t+12*MIN
    return dict(count=len(returns),wins=int((np.array(returns)>0).sum()),
                mean_bp=float(np.mean(returns)*10000) if returns else None)

def run():
    model=Stack()
    data=dict(np.load(DATA/'split17.npz'))
    if (DATA/'holdout.csv').exists():
        df=pd.read_csv(DATA/'holdout.csv',dtype={'symbol':str},keep_default_na=False,na_values={'trade':['']})
    else:
        from ms_validate import samples
        rows,_=samples()
        df=pd.DataFrame([dict(symbol=s,t=t,turn=a,state=b,trade=trade,zero=0,
            rule=int(w[-1,4]<min(w[-4:-1,4]))-int(w[-1,4]>max(w[-4:-1,4])),
            trend=int(np.sign(w[-1,4]-w[-11,4]))) for s,t,w,a,b,trade in rows])
    assert np.array_equal(df.symbol,data['s']) and np.array_equal(df.t,data['t'])
    assert np.array_equal(df[['turn','state']],data['y'][0])
    output={}
    for task,key,base,rule in [(0,'turn','event','rule'),(1,'state','direction','trend')]:
        bundle=model.bundles[task]
        p=bundle['meta'].predict_proba(design(bundle,data['x'],data['w']))
        assert np.allclose(p[:3],model.scores(data['w'][:3],data['t'][:3])[task],atol=1e-5)
        pred='stack_'+key
        df[pred]=[choice(row,bundle['threshold']) for row in p]
        output[key]={name:metrics(df,key,name) for name in (pred,base,rule,'zero') if name in df}
        output[key]['threshold']=bundle['threshold']
        output[key]['segments']={}
        for label,seg in df.groupby((df.t//3600000%24//6)*6):
            output[key]['segments'][str(label)]=metrics(seg,key,pred)
        print(key,bundle['threshold'],[(k,round(v['classes']['macro avg']['f1-score'],5)) for k,v in output[key].items() if isinstance(v,dict) and 'classes' in v])
    output['paper']=simulate(df)
    print(output['paper'])
    df.to_csv(DATA/'decisions.csv',index=False)
    (DATA/'stack_metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=='__main__': run()
