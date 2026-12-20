"""Minute features and alternate confirmation labels. Per UTC day and symbol."""
import hashlib
import json
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as windows
from ms_feed import DATA
from ms_features import anna15,build_extra,INPUT_COLUMNS,valid

DIR=DATA/'study_v2'
H=(3,5,10,15)
def make_x(w,t):
    # All features use the last 64 completed bars, never the confirmation window.
    x=np.log(w[:,:,4])
    delta=np.diff(x,axis=1)
    vol=np.maximum(delta.std(1,ddof=1),1e-6)
    extra=[]
    for n in (3,5,10,15,30,63):
        r=x[:,-n-1:-1]-x[:,[-1]]
        extra.extend((r.min(1)/vol,r.max(1)/vol,(r>0).mean(1),(r<0).mean(1),
                      (delta[:,-n:]==0).mean(1),np.sign(delta[:,-n:]).mean(1)))
    return np.nan_to_num(np.column_stack([anna15(w,t),build_extra(w),*extra]).astype('float32'))
def part(g):
    v=g[INPUT_COLUMNS].to_numpy(float)
    if len(v)<79:return
    assert valid(v).all()
    idx=np.arange(63,len(v)-15)
    x=np.log(v[:,4])
    changes=np.diff(np.unique(v[:64,4]))
    step=changes.min()/np.median(v[:64,4]) if len(changes) else 0
    sigma=windows(np.diff(x),63)[:len(idx)].std(1,ddof=1)
    limit=np.maximum(3*step,.65*sigma*np.sqrt(3))
    c=x[idx]
    l=windows(x,3)[idx-3]
    target={}
    for n in H:
        r=windows(x,n)[idx+1]
        a=(c<=l.min(1))&(c<r.min(1))&(np.minimum(l.max(1),r.max(1))-c>=limit)
        b=(c>=l.max(1))&(c>r.max(1))&(c-np.maximum(l.min(1),r.min(1))>=limit)
        y=a.astype(int)-b.astype(int)
        last=-99
        for j in np.flatnonzero(y):
            if j-last<4:y[j]=0
            else:last=j
        target['h'+str(n)]=y
    z=windows(x,10)[idx+1]-c[:,None]
    sign=np.sign(z[:,-1]).astype(int)
    target['state']=np.where((abs(z[:,-1])>np.maximum(3*step,sigma*np.sqrt(10)))&((z*sign[:,None]>0).sum(1)>=7),sign,0)
    target['joint']=np.where(target['state']==target['h3'],target['state'],0)
    keep=(windows(v[:,5],64)[:len(idx)]==0).sum(1)<=32
    if not keep.any():return
    idx=idx[keep]
    t=g.timestamp.to_numpy()[idx]
    d=pd.DataFrame({k:y[keep] for k,y in target.items()})
    d['symbol']=g.symbol.iloc[0];d['t']=t;d['liquid']=v[idx,5]>0
    w=windows(v,64,axis=0).transpose(0,2,1)[idx-63]
    return d,make_x(w,t)
def prepare():
    DIR.mkdir(exist_ok=True,parents=True)
    files=sorted((DATA/'tf_source').glob('*.csv'))+sorted((DATA/'eval_oct').glob('*.csv'))+sorted((DATA/'2026-12-17').glob('*.csv'))
    assert len(files)==512+48+53
    manifest={}
    groups={}
    for f in files:
        date=f.name[:10] if f.parent.name!='2026-12-17' else '2026-12-17'
        key='fit' if date<='2026-10-05' else 'meta' if date<='2026-10-10' else 'valid' if date<='2026-10-15' else 'oct' if date<'2026-12' else 'dec'
        groups.setdefault(key,[]).append((date,f))
    for key,group in groups.items():
        parts=[]
        for date,f in group:
            data=pd.read_csv(f,dtype={'symbol':str},keep_default_na=False).sort_values('timestamp')
            manifest[str(f.relative_to(DATA))]=hashlib.sha256(f.read_bytes()).hexdigest()
            assert data.symbol.nunique()<=1 and data.timestamp.is_unique
            assert (data.timestamp//86400000==pd.Timestamp(date).value//86400000000000).all()
            for _,g in data.groupby(data.timestamp.diff().ne(60000).cumsum()):
                result=part(g)
                if result:parts.append(result)
        d=pd.concat([p[0] for p in parts],ignore_index=True)
        d.to_pickle(DIR/(key+'.pkl'))
        np.save(DIR/(key+'.npy'),np.concatenate([p[1] for p in parts]))
        print(key,len(d),flush=True)
    (DIR/'manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':prepare()
