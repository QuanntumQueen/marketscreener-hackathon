"""Внешняя оценка замороженных моделей по полным архивам декабря."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ms_feed import DATA
from ms_validate import samples
from ms_compare_dec import load_frozen, predict_windows, compare

OUT = DATA / "holdout20"


def evaluate(day, models):
    date=f"2026-12-{day}"
    rows,audit=samples(date)
    audit["files_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted((DATA/date).glob('*.csv'))}
    print(date,len(rows),flush=True)
    if not rows:
        raise ValueError(f"Нет допустимых окон за {date}")
    frame=pd.DataFrame([(s,t,a,b,r) for s,t,w,a,b,r in rows],
                       columns=["symbol","t","close","state","trade"])
    if frame.duplicated(["symbol","t"]).any():
        raise ValueError("Повторные ключи")
    chunks=[]
    probabilities=[]
    for start in range(0,len(frame),2048):
        part=frame.iloc[start:start+2048]
        w=np.stack([r[2] for r in rows[start:start+2048]])
        chunks.append(predict_windows(part,w,*models,probabilities=probabilities))
    np.save(OUT/f"prob{day}.npy",np.vstack(probabilities))
    result=pd.concat(chunks,ignore_index=True)
    result["trade"]=frame.trade
    result.to_pickle(OUT/f"pred{day}.pkl")
    (OUT/f"audit{day}.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    return result


def aggregate(frame):
    groups=list(frame.groupby("day"))+[("all",frame)]
    report=pd.DataFrame([dict(period=key,**row) for key,g in groups
                         for row in compare(g,10000,20261220)])
    return report


def virtual(frame):
    rows=[]
    for date,df in list(frame.groupby("day"))+[("all",frame)]:
        df=df.sort_values(["symbol","t"])
        for method in ["rule","decision","v2_selected"]:
            closed={}
            rets=[]
            misses=0
            for row in df.itertuples():
                side=getattr(row,method)
                if not row.active or not side or row.t<closed.get(row.symbol,0):
                    continue
                # После решения резервируем интервал даже при неизвестной цене выхода.
                closed[row.symbol]=row.t+12*60000
                if pd.isna(row.trade):
                    misses+=1
                else:
                    rets.append(side*row.trade*1e4)
            r=np.asarray(rets)
            rows.append([date,method,len(r),misses,*([np.mean(r),np.mean(r)-12,
                         np.median(r)-12,np.mean(r>12)*100] if len(r) else [np.nan]*4)])
    return pd.DataFrame(rows,columns=["period","method","trades","missing","gross_bp",
                                        "net_bp","median_net_bp","positive_pct"])


def purge35(frame,seen):
    excluded=np.zeros(len(frame),dtype=bool)
    for symbol,group in frame.groupby("symbol"):
        times=np.sort(seen.loc[seen.symbol==symbol,"t"].to_numpy())
        if not len(times):continue
        ix=group.index.to_numpy()
        left=np.searchsorted(times,group.t.to_numpy()-73*60000,side="left")
        right=np.searchsorted(times,group.t.to_numpy()+73*60000,side="right")
        excluded[ix]=left!=right
    return ~excluded

def event_ab35(frame):
    from ms_compare_dec import summarize
    names,ids=np.unique(frame.symbol.to_numpy(),return_inverse=True)
    n=len(names)
    weights=np.random.default_rng(20261220).multinomial(n,np.full(n,1/n),size=10000)
    y=frame.close.to_numpy(dtype=int)
    scores={}
    for key in ["v2_turn","turn_union"]:
        z=np.where(frame.active,frame[key],0).astype(int)
        scores[key]=summarize(y,z,ids,weights)
    a,boots,*_=scores["v2_turn"]
    b,other,*_=scores["turn_union"]
    return b-a,*np.quantile(other-boots,[.025,.975])

def mix_votes(event1,event2,threshold1,threshold2):
    """Равные веса после деления на исходные пороги. Проверяем крайние классы."""
    a=np.asarray(event1,dtype=float)
    b=np.asarray(event2,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or min(threshold1,threshold2)<=0:
        raise ValueError("Неверные размерности или порог")
    v=0.5*(a/threshold1+b/threshold2)
    return np.where(np.maximum(v[:,0],v[:,2])>=1,np.sign(v[:,2]-v[:,0]),0).astype(int)

def mix_summary(frame, probs, cuts):
    from sklearn.metrics import f1_score
    rows=[]
    for j,key in ((0,"close"),(3,"state")):
        a,b=probs[:,j:j+3],probs[:,j+6:j+9]
        cut1,cut2=cuts[key]
        y=frame[key].to_numpy(dtype=int)
        for label,pred in (("V1",mix_votes(a,a,cut1,cut1)),("V2",mix_votes(b,b,cut2,cut2)),
                           ("mix",mix_votes(a,b,cut1,cut2))):
            z=np.where(frame.active,pred,0)
            rows.append([key,label,len(z),int((z!=0).sum()),int(((z!=0)&(z==y)).sum()),
                         f1_score(y,z,labels=[-1,0,1],average="macro",zero_division=0)])
    return pd.DataFrame(rows,columns=["target","method","n","signals","hits","macro_f1"])


def parity(day, recording):
    d,w=joblib.load(recording)
    if not {"v1","v2"}.issubset(d.columns):
        d=d.copy()
        q=predict_windows(d,w,*load_frozen())
        d['v1']=q.v1_turn
        d['v2']=q.v2_turn*q.active
    predictions=pd.read_pickle(OUT/f"pred{day}.pkl")
    joined=predictions.merge(d.reset_index(drop=True).reset_index(names="idx"),on=["symbol","t"],
                             validate="one_to_one",suffixes=("_archive","_stream"))
    exact=rd=0
    for symbol,g in joined.groupby("symbol"):
        raw=pd.read_csv(DATA/f"2026-12-{day}"/(symbol+".csv")).set_index('timestamp')
        stamps=g.t.to_numpy()[:,None]+np.arange(-63,1)*60000
        bars=raw.loc[stamps.ravel(),["rd_value","open","high","low","close","volume"]].to_numpy().reshape(-1,64,6)
        captured=w[g.idx.to_numpy()]
        exact+=int(np.all(bars==captured,axis=(1,2)).sum())
        rd+=int(np.all(bars[:,:,0]==captured[:,:,0],axis=1).sum())
    return dict(day=day,stream=len(d),common=len(joined),full_equal=exact,rd_equal=rd,
                close_equal=int((joined.close_archive==joined.close_stream).sum()),
                v1_equal=int((joined.v1_turn==joined.v1).sum()),
                v2_equal=int((joined.v2_turn*joined.active==joined.v2).sum()))


def checks(frame,days,models,seen_files):
    if seen_files:
        seen=pd.concat([joblib.load(p)[0] for p in seen_files],ignore_index=True)
        fresh=frame.loc[purge35(frame,seen)]
        for_day={}
        for file in seen_files:
            data=joblib.load(file)[0]
            dates=pd.to_datetime(data.t,unit="ms",utc=True).dt.strftime("%Y-%m-%d").unique()
            if len(dates)==1 and dates[0] in set(frame.day):
                day=int(dates[0][-2:])
                if day in for_day:raise ValueError("Ожидается один файл на день")
                for_day[day]=file
        if for_day:
            pd.DataFrame([parity(k,v) for k,v in sorted(for_day.items())]).to_csv(
                OUT/"archive_parity.csv",index=False)
        if len(fresh):
            pd.DataFrame(compare(fresh,10000,20261220)).to_csv(
                OUT/"archive_fresh.csv",index=False,float_format="%.8f")
    model,candidate=models
    cuts={"close":(model.event_threshold,candidate["cut"]["h3"]),
          "state":(model.d["enter"],candidate["cut"]["state"])}
    probs=np.vstack([np.load(OUT/f"prob{day}.npy") for day in days])
    groups=list(frame.groupby("day"))+[("all",frame)]
    table=pd.concat([mix_summary(df,probs[df.index],cuts).assign(period=period)
                     for period,df in groups])
    table.to_csv(OUT/"archive_mix.csv",index=False,float_format="%.8f")
    print("Разница объединения и V2 с интервалом",event_ab35(frame))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days",type=int,nargs="+",default=[18,19])
    parser.add_argument("--seen",type=Path,nargs="+",help="Доверенные файлы joblib с просмотренными окнами")
    args=parser.parse_args()
    if len(set(args.days))!=len(args.days) or not set(args.days)<=set([17,18,19]):
        parser.error("Нужны уникальные дни с 17 по 19 декабря")
    OUT.mkdir(exist_ok=True,parents=True)
    models=load_frozen()
    frame=pd.concat([evaluate(day,models) for day in sorted(args.days)],ignore_index=True)
    checks(frame,sorted(args.days),models,args.seen)
    report=aggregate(frame)
    report.to_csv(OUT/"archive_scores.csv",index=False,float_format="%.8f")
    virtual(frame).to_csv(OUT/"archive_virtual.csv",index=False,float_format="%.8f")
    cols=["period","target","n","baseline","candidate","baseline_f1","candidate_f1","delta_p025","delta_p975"]
    print(report.loc[report.block_last_zero,cols].round(5).to_string(index=False))


if __name__=="__main__":
    main()
