"""Воспроизведение оценки по записям API без отправки во внешние сервисы.

В каждом дневном каталоге ожидается raw/*.json с receivedAt и envelope.
Если есть results.jsonl, сверяем прогнозы по символу и минуте.
Относительный шаг цены берём из первых 20 дней октябрьского архива.
"""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
import joblib
from ms_engine import INPUT_COLUMNS as MODEL_COLUMNS, MIN, check
from ms_compare_dec import run

def read_day(day):
    rows = {}
    seen = set()
    delays = []
    statuses = {}
    paths=(day/"raw").glob("*.json")
    def received_time(path):
        return int(json.loads(path.read_bytes())["receivedAt"]),path.name
    for path in sorted(paths,key=received_time):
        capture = json.loads(path.read_bytes())
        env = capture["envelope"]
        received = int(capture["receivedAt"])
        for item in env["items"]:
            code = check(env, item, received)
            statuses[code] = statuses.get(code,0)+1
            if item.get("state")!="READY":
                continue
            symbol, end = item["symbol"], item["windowEndTimestamp"]
            if len(item["features"])!=64 or item["windowStartTimestamp"]!=end-63*MIN:
                raise ValueError("Неполное окно")
            # Для сравнения с опубликованными ответами сохраняем и неликвидные
            # бары в истории. Окно для оценки фильтруем отдельно.
            if code not in (None, "OK", "LOW_LIQUIDITY"):
                continue
            for j,bar in enumerate(item["features"]):
                key = (symbol, end+(j-63)*MIN)
                rows.setdefault(key, [*bar,0,0])
                if rows[key][:6] != list(bar):
                    raise ValueError("Версии одной минуты не совпадают. Нужен отдельный аудит.")
            if (symbol,end) not in seen:
                seen.add((symbol,end))
                rows[symbol,end][-2:] = [received,(item.get("rdProvenance") or [{}])[-1].get("featureWindowReadyAt") or 0]
                delays.append((received-end-MIN)/1000)
    if not rows:
        raise ValueError(f"Нет данных в {day}")
    print(day.name,statuses,len(seen),float(np.median(delays)))
    return pd.DataFrame([[s,t,*v] for (s,t),v in rows.items()],
                        columns=["symbol","t",*MODEL_COLUMNS,"received","ready"])

def ticks_from_archive(archive, wanted):
    ticks={}
    with ZipFile(archive) as z:
        names=[n for n in z.namelist() if n.startswith("raw/marketscreener/") and n.endswith(".csv")]
        for symbol in wanted:
            files=[name for name in names if Path(name).stem==symbol]
            if not files:continue
            pieces=[]
            for name in files:
                with z.open(name) as stream:
                    pieces.append(pd.read_csv(stream,usecols=["timestamp","close"]))
            frame=pd.concat(pieces,ignore_index=True)
            frame=frame.loc[frame.timestamp<pd.Timestamp("2026-10-21",tz="UTC").value//1000000]
            c=frame.loc[~frame.timestamp.duplicated(keep=False),"close"].to_numpy(dtype=float)
            diff=np.diff(np.unique(c))
            if len(diff):ticks[symbol]=diff.min()/np.median(c)
    return ticks

def label_day(data, ticks):
    obs=data.sort_values(['symbol','t'])
    got=obs[obs.received>0]
    print('observations',len(obs),len(got),got.symbol.nunique())
    for col in ['ready','received']:
        dt=(got[col]-got.t-60000)/1000
        if not (got[col]>0).any():continue
        print(col,np.nanpercentile(dt[got[col]>0],[0,10,50,90,100]),(dt>=240).sum())
    windows=[]
    rows=[]
    for symbol,f in obs.groupby('symbol'):
        f=f.reset_index(drop=True)
        ts=f.t.to_numpy()
        v=f[MODEL_COLUMNS].to_numpy(dtype=float)
        for seg in np.split(np.arange(len(ts)),np.flatnonzero(np.diff(ts)!=60000)+1):
            if len(seg)<67:continue
            i=seg[63:-3]
            left=i[:,None]+np.arange(-3,0)
            right=i[:,None]+np.arange(1,4)
            h,l,c=v[:,2],v[:,3],v[:,4]
            x=np.log(c)
            hist=i[:,None]+np.arange(-63,1)
            step=ticks.get(symbol,0)
            std=np.diff(x[hist],axis=1).std(1,ddof=1)
            threshold=np.maximum(3*step,.65*std*np.sqrt(3))
            a=(x[i]<=x[left].min(1))&(x[i]<x[right].min(1))&(np.minimum(x[left].max(1),x[right].max(1))-x[i]>=threshold)
            b=(x[i]>=x[left].max(1))&(x[i]>x[right].max(1))&(x[i]-np.maximum(x[left].min(1),x[right].min(1))>=threshold)
            scale=np.abs(c[hist[:,4:]]-c[hist[:,1:-3]]).mean(1)
            top=(h[i]>=h[left].max(1))&(h[i]>=h[right].max(1))&(h[i]-np.maximum(l[left].min(1),l[right].min(1))>=.65*scale)
            bot=(l[i]<=l[left].min(1))&(l[i]<=l[right].min(1))&(np.minimum(h[left].max(1),h[right].max(1))-l[i]>=.65*scale)
            good=(scale>0)&~(top&bot)
            def spaced(y):
                last=-4
                for j in np.flatnonzero(y):
                    if j-last<4:y[j]=0
                    else:last=j
                return y
            y=spaced(a.astype(int)-b)
            z=spaced((bot.astype(int)-top)*good)
            for j,k in enumerate(i):
                w=v[hist[j]]
                if (w[:,5]==0).sum()>32 or not f.received.iloc[k]:continue
                label=9
                if k+10<=seg[-1]:
                    moves=x[k+1:k+11]-x[k]
                    sign=np.sign(moves[-1])
                    label=int(sign) if abs(moves[-1])>max(3*step,std[j]*np.sqrt(10)) and (moves*sign>0).sum()>=7 else 0
                received,ready=int(f.received.iloc[k]),f.ready.iloc[k]
                row_delay=received-int(ts[k])-MIN
                rows.append([symbol,ts[k],y[j],z[j] if good[j] else 9,label,10000*(c[k+3]/c[k]-1),received,ready,row_delay])
                windows.append(w)
    if not rows:
        raise ValueError("Нет подтверждённых разворотов на допустимых окнах")
    result=pd.DataFrame(rows,columns=['symbol','t','close','wick','state','ret','received','ready','delivery_ms'])
    print("Окон без подтверждения или вне фильтра",len(got)-len(rows),
          "Получены после подтверждения",int((result.delivery_ms>=3*MIN).sum()))
    return result,np.stack(windows)

def evaluate(days,archive,out):
    inputs=[read_day(day) for day in days]
    ticks=ticks_from_archive(archive,set().union(*(set(f.symbol) for f in inputs)))
    out.mkdir(exist_ok=True,parents=True)
    sources=[]
    for day,frame in zip(days,inputs):
        dates = pd.to_datetime(frame.loc[frame.received>0,"t"],unit="ms",utc=True)
        if dates.empty:
            raise ValueError(f"Нет принятых окон в {day}")
        if dates.dt.date.nunique()==1:
            frame.to_csv(out/f"obs{dates.dt.day.iloc[0]}.csv",index=False)
        d,w=label_day(frame,ticks)
        source=day/"results.jsonl"
        if source.exists():
            records=[json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            logged=pd.DataFrame([[r["symbol"],r["windowEndTimestamp"],r["direction"],
                                  {"TURN_UP":1,"NO_TURN":0,"TURN_DOWN":-1}[r["predicted_turn_event"]]]
                                 for r in records if r.get("predicted_turn_event")],
                                columns=["symbol","t","adir","anna"])
            d=d.merge(logged,how="left",on=["symbol","t"],validate="one_to_one")
        dest=out/(day.name+".pkl")
        joblib.dump((d,w),dest)
        sources.append(dest)
    run(sources).to_csv(out/"compare_dec.csv",index=False,float_format="%.8f")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("days",type=Path,nargs="+")
    cli.add_argument("--archive",type=Path,default=Path("data/marketscreener-2026-10-v1.zip"))
    cli.add_argument("--out",type=Path,default=Path("private_live/review"))
    args=cli.parse_args()
    evaluate(args.days,args.archive,args.out)
