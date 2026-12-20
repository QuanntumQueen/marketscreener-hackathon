"""Отложенные сутки. Пороги зафиксированы по октябрю."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report
from ms_engine import Engine, INPUT_COLUMNS, MIN, valid, choice
from ms_archive import folder, DAY, DATA

def samples(day=DAY, variant=0):
    folder=DATA/day
    files=sorted(folder.glob('*.csv'))
    expected={'2026-12-14':65,'2026-12-15':67,'2026-12-16':66,'2026-12-17':53,
              '2026-12-18':112,'2026-12-19':193}
    if day not in expected or len(files)!=expected[day]:
        raise ValueError(f'Неполный архив {day}, файлов {len(files)} из {expected.get(day)}')
    count=segments=0
    rows=[]
    for path in files:
        frame=pd.read_csv(path,dtype={'symbol':str},keep_default_na=False).sort_values('timestamp')
        count+=len(frame)
        assert frame.symbol.eq(path.stem).all() and frame.timestamp.is_unique
        assert pd.to_datetime(frame.timestamp,unit='ms',utc=True).dt.strftime('%Y-%m-%d').eq(day).all()
        for _,g in frame.groupby(frame.timestamp.diff().ne(MIN).cumsum()):
            if len(g)<74: continue
            v=g[INPUT_COLUMNS].to_numpy(float)
            assert valid(v).all()
            segments+=1
            x=np.log(v[:,4])
            # Фиксированный масштаб по первому окну сегмента, без будущих цен.
            steps=np.diff(np.unique(v[:64,4]))
            tick=steps.min()/np.median(v[:64,4]) if len(steps) else 0
            last=-100
            for i in range(63,len(v)-10):
                w=v[i-63:i+1]
                sigma=np.diff(x[i-63:i+1]).std(ddof=1)
                left,right=x[i-3:i],x[i+1:i+4]
                limit=max(3*tick,(.65,.5,.8)[variant]*sigma*np.sqrt(3))
                a=0
                if i-last>=4:
                    if x[i]<=min(left) and x[i]<min(right) and min(max(left),max(right))-x[i]>=limit: a=1
                    if x[i]>=max(left) and x[i]>max(right) and x[i]-max(min(left),min(right))>=limit: a=-1
                if a: last=i
                if (w[:,5]==0).sum()>32: continue
                r=x[i+1:i+11]-x[i]
                b=0
                threshold=(max(3*tick,sigma*np.sqrt(10)),.002,.002)[variant]
                if abs(r[-1])>threshold and ((r*np.sign(r[-1]))>(.002 if variant==2 else 0)).sum()>=7:
                    b=int(np.sign(r[-1]))
                trade=None
                if i+12<len(v) and min(v[i+2,5],v[i+12,5],v[i,5])>0:
                    trade=v[i+12,1]/v[i+2,1]-1
                rows.append((path.stem,int(g.timestamp.iloc[i]),w,a,b,trade))
    return rows,dict(files=len(files),bars=count,segments=segments,windows=len(rows),symbols=len(set(r[0] for r in rows)))

def evaluate():
    rows,summary=samples()
    model=Engine()
    windows=np.stack([r[2] for r in rows])
    times=[r[1] for r in rows]
    predictions=[]
    for mask in [False,True]:
        if mask: windows[:,:,0]=0
        e,d=model.scores(windows,times)
        prev=0
        for j,(s,t,w,a,b,trade) in enumerate(rows):
            if not j or rows[j-1][:2]!=(s,t-MIN): prev=0
            event=choice(e[j],.85)
            prev=choice(d[j],.65,prev,.55)
            if not mask:
                c=w[:,4]
                rule=int(c[-1]<min(c[-4:-1]))-int(c[-1]>max(c[-4:-1]))
                predictions.append(dict(symbol=s,t=t,turn=a,state=b,event=event,direction=prev,
                    rule=rule,trend=int(np.sign(c[-1]-c[-11])),trade=trade))
            else: predictions[j].update(mask_event=event,mask_direction=prev)
    df=pd.DataFrame(predictions)
    df['zero']=0
    for target,cols in [('turn',['event','mask_event','rule','zero']),('state',['direction','mask_direction','trend','zero'])]:
        summary[target]={c:f1_score(df[target],df[c],labels=[-1,0,1],average='macro',zero_division=0) for c in cols}
        summary[target]['classes']=classification_report(df[target],df[cols[0]],labels=[-1,0,1],output_dict=True,zero_division=0)
    deals=[]
    until={}
    for r in df.itertuples():
        if r.event and r.event==r.direction and r.t>=until.get(r.symbol,0) and pd.notna(r.trade):
            deals.append([r.symbol,r.t,r.event,r.event*r.trade-.0012])
            until[r.symbol]=r.t+12*MIN
    summary['trades']=len(deals)
    summary['net_bp']=float(np.mean([d[-1] for d in deals])*10000) if deals else None
    df.to_csv(DATA/'holdout.csv',index=False)
    pd.DataFrame(deals,columns=['symbol','t','side','net']).to_csv(DATA/'deals.csv',index=False)
    (DATA/'report.json').write_text(json.dumps(summary,indent=2))
    print({k:v if not isinstance(v,dict) else {i:x for i,x in v.items() if i!='classes'} for k,v in summary.items()})

if __name__=='__main__': evaluate()
