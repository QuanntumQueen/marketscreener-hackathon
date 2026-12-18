"""Подготовка воспроизводимых временных выборок для двух ансамблей."""
import json, hashlib
import numpy as np
from ms_validate import samples
from ms_feed import DATA
from ms_features import vector, build_extra

def prepare(day):
    date='2026-12-'+str(day)
    rows,summary=samples(date)
    ids=np.arange(len(rows))
    if day<16:
        ids=np.sort(np.random.default_rng(day).choice(ids,min(3000,len(ids)),replace=False))
    selected=[rows[i] for i in ids]
    labels=[[r[3:5] for r in selected]]
    if day<16:
        for variant in (1,2):
            alt,_=samples(date,variant)
            assert all(alt[i][:2]==r[:2] for i,r in zip(ids,selected))
            labels.append([alt[i][3:5] for i in ids])
    times=np.array([r[1] for r in selected])
    symbols=np.array([r[0] for r in selected])
    w=np.stack([r[2] for r in selected])
    print(date,summary,len(ids),np.unique(times//3600000%24,return_counts=True),flush=True)
    x=matrix(w,times)
    np.savez(DATA/f'split{day}.npz',w=w,t=times,s=symbols,x=x,y=np.array(labels))
    summary.update(selected=len(ids),first=int(times.min()),last=int(times.max()),
        files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((DATA/date).glob('*.csv'))})
    (DATA/f'audit{day}.json').write_text(json.dumps(summary,indent=2))

def matrix(w,times):
    return np.column_stack([np.vstack([vector(a,int(t)) for a,t in zip(w,times)]),build_extra(w)])

if __name__=='__main__':
    for day in (14,15,16,17):
        prepare(day)
