"""Обучение, выбор порога и независимый по времени прогон Decision."""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from ms_decision import actions,features,checksum,FILE,VERSION,STACK,Stack,choice
from ms_stack import design
from ms_metrics import metrics
from ms_feed import DATA
from ms_engine import MIN

def inputs(model,day):
    with np.load(DATA/f'split{day}.npz') as raw:
        t=raw['t']
        minute=t//MIN%1440
        assert np.all(t//(1440*MIN)==pd.Timestamp(f'2026-12-{day}',tz='UTC').value//86400000000000)
        if day==16:
            train=(minute-63>=720)&(minute+10<1200)
            valid=(minute-63>=1200)&(minute+10<1440)
            keep=train|valid
        else: keep=np.ones(len(t),bool)
        x,w=raw['x'][keep],raw['w'][keep]
        turn,state=raw['y'][0,keep].T
        df=pd.DataFrame(dict(symbol=raw['s'][keep],t=t[keep],truth=np.where(turn==state,turn,0),
            liquid=w[:,-1,5]>0))
        df['part']=np.where(train[keep],'train','valid') if day==16 else 'test'
    p,q=[b['meta'].predict_proba(design(b,x,w)) for b in model.bundles]
    df['event']=[choice(v,model.event_threshold) for v in p]
    df['state']=[choice(v,model.d['enter']) for v in q]
    df['rule']=np.where(df.event==df.state,df.event,0)
    df['none']=0
    df['base_version']=Stack.version
    df['timeframe']='1m'
    df['event_available_ms']=df['state_available_ms']=df.t+MIN
    df['label_available_ms']=df.t+11*MIN
    df['timing']='nominal_close'
    df[['event_down','event_none','event_up']]=p
    df[['state_down','state_none','state_up']]=q
    return df,p,q

def stats(frame,key):
    score=metrics(frame,'truth',key)
    signal=frame[key]!=0
    wrong=signal&(frame[key]!=frame.truth)
    return dict(n=len(frame),macro_f1=score['classes']['macro avg']['f1-score'],signals=int(signal.sum()),
        false=int(wrong.sum()),no_signal=float((~signal).mean()),
        precision=float((signal&~wrong).sum()/signal.sum()) if signal.any() else None,
        **score)

def evaluate(df):
    return {k:stats(df,k) for k in ['none','event','state','rule','decision']}

def run():
    base=Stack()
    df,p,q=inputs(base,16)
    a=df.part.eq('train').to_numpy()
    b=df.part.eq('valid').to_numpy()
    assert df.t[a].max()+11*MIN<=df.t[b].min()-63*MIN
    assert (df.t[a].min()-63*MIN)>=pd.Timestamp('2026-12-16 12:00',tz='UTC').value//1000000
    # Зеркальные классы для одинакового отношения к росту и снижению.
    x=np.vstack([features(p[a],q[a]),features(p[a,::-1],q[a,::-1])])
    y=df.truth.to_numpy()[a]
    model=LogisticRegression(C=.3,max_iter=1500,tol=1e-7).fit(x,np.r_[y,-y])
    assert model.n_iter_.max()<1500
    proba=model.predict_proba(features(p[b],q[b]))
    def quality(bound):
        sign=actions(df.event.to_numpy()[b],proba,bound)
        sign[~df.liquid.to_numpy()[b]]=0
        return f1_score(df.truth[b],sign,labels=[-1,0,1],average='macro',zero_division=0)
    threshold=max(np.arange(1,151)/200,key=lambda t:(quality(t),t))
    art=dict(base=Stack.version,sha256=checksum(STACK),version=VERSION,model=model,threshold=float(threshold))
    joblib.dump(art,FILE,compress=3)
    print('validation',threshold,quality(threshold),flush=True)
    # Прогнозы на 17 декабря вычисляются только после фиксации модели.
    test,r,s=inputs(base,17)
    assert df.t[b].max()+11*MIN<=test.t.min()-63*MIN
    result=dict(version=VERSION,sha256=checksum(FILE),threshold=float(threshold),
        train_counts=df.truth[a].value_counts().sort_index().tolist(),train_n=int(a.sum()))
    for name,frame,e,d in [('valid',df[b].copy(),p[b],q[b]),('test',test,r,s)]:
        prob=art['model'].predict_proba(features(e,d))
        frame[['sell','absent','buy']]=prob
        frame['decision']=actions(frame.event,prob,threshold)
        frame.loc[~frame.liquid,['decision','rule','state','event']]=0
        frame['version']=VERSION
        frame.to_csv(DATA/f'decision-{name}.csv',index=False)
        result[name]=evaluate(frame)
        print(name,[(k,round(v['macro_f1'],4),v['signals'],v['false']) for k,v in result[name].items()])
        if name=='test':
            result['periods']={str(h):evaluate(part) for h,part in frame.groupby(frame.t//MIN%1440//360*6)}
    (DATA/'decision_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': run()
