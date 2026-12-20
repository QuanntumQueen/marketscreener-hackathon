"""Local MarketScreener viewer."""
from collections import Counter
import json, time, io, re, threading, functools, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from ms_feed import ROOT, DATA, snapshot, FeedAccessError
from ms_tf import STEPS, HISTORY, FIELDS, aggregate, vectors, threadpool_limits
from ms_engine import EVENT, STATE, MIN, choice, liquid_windows, valid_probabilities, check
from ms_decision import ACTIONS, actions, features
from ms_service import load_models, Runtime
from ms_shadow import Shadow
import pandas as pd
import numpy as np

lock = threading.Lock()
model, tf_artifact, release = load_models(ROOT/'artifacts', 'decision')
diagnostics = Shadow(ROOT/'artifacts',release) if os.getenv('MS_SHADOW')=='1' else None
live_runtime = None
tf_models = tf_artifact['models']
PORT = int(os.getenv('MS_DASHBOARD_PORT','8780'))
live_updates = set()
feed_empty = True
feed_summary = {}
archive = sorted({f.stem.split('_')[-1] for f in (DATA/'tf_source').glob('*.csv') if re.fullmatch('[A-Z0-9]+', f.stem.split('_')[-1])})
record, stream = {}, {}
last_fetch = 0
rank_file = ROOT/'rank-reference.json'
rank_reference = json.loads(rank_file.read_bytes()) if rank_file.exists() else None
if rank_reference and (rank_reference['model']!=model.version or len(rank_reference['cut'])!=100
        or not np.isfinite(rank_reference['cut']).all() or min(np.diff(rank_reference['cut']))<0):
    raise ValueError('INVALID_RANK_REFERENCE')

def add(store, item, result=None):
    rows = store.setdefault(item['symbol'], {})
    end = item['windowEndTimestamp']
    for i, (_,o,h,l,c,v) in enumerate(item['features']):
        t = end-(63-i)*MIN
        rows.setdefault(t, [t,o,h,l,c,v,None])
    if result and result['status']=='OK' and not rows[end][-1]:
        r = result
        rows[end][-1] = [EVENT.index(r['predicted_turn_event'])-1, STATE.index(r['predicted_turn_state'])-1,
            r['paperSide'], [r['event_probabilities'][k] for k in EVENT],
            [r['state_probabilities'][k] for k in STATE],
            [r['decision_probabilities'][k] for k in ACTIONS],
            r['skip_reason'],r['receivedAt']]
        if 'shadow' in r: rows[end][-1].append(r['shadow'])

def read_record():
    """Восстанавливаем историю только из снимков и ответов с тем же receivedAt."""
    import sqlite3
    path = DATA/'decision-receipts.json'
    receipts = json.loads(path.read_bytes()) if path.exists() else []
    db = DATA/'dashboard-state'/'inference.sqlite'
    if db.exists():
        from contextlib import closing
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
            receipts.extend(json.loads(row[0]) for row in conn.execute(
                'SELECT payload FROM delivered WHERE version=? ORDER BY stamp DESC LIMIT 3000',
                (model.version,)))
    by_time={}
    for r in receipts:
        if r.get('model_version')==model.version and r.get('status')=='OK':
            by_time.setdefault(int(r['receivedAt']),{})[r['symbol'],r['windowEndTimestamp']]=r
    for stamp,group in sorted(by_time.items()):
        f=DATA/f'{stamp}.json'
        if not f.exists(): continue
        env=json.loads(f.read_bytes())
        for item in env['items']:
            r=group.get((item.get('symbol'),item.get('windowEndTimestamp')))
            if r and check(env,item,stamp) is None:
                add(record,item,r)


def restore_stream(now):
    """Возвращаем последние полчаса из проверенных квитанций без повторной выдачи сигналов."""
    for symbol,series in record.items():
        valid_times=[t for t,row in series.items() if row[6] and
                     now-30*MIN<t+MIN<=now and t+MIN<=row[6][7]<=now]
        if not valid_times:
            continue
        first,last=min(valid_times),max(valid_times)
        allowed=set(valid_times)
        target=stream.setdefault(symbol,{})
        for t,row in series.items():
            if first-63*MIN<=t<=last:
                target.setdefault(t,[*row[:6],row[6] if t in allowed else None])


def live():
    global last_fetch, feed_empty, live_runtime, feed_summary
    if time.monotonic()-last_fetch <= 30 and last_fetch:
        return
    now,env = snapshot()
    live_updates.clear()
    items=env["items"]
    feed_empty=not items
    codes=[check(env,item,now) for item in items]
    if any(code is None for code in codes):
        if live_runtime is None:
            live_runtime=Runtime(ROOT/'artifacts',DATA/'dashboard-state','decision')
        if not live_runtime.ready:
            raise RuntimeError("DASHBOARD_MODEL")
        results=live_runtime.predict_many(env,items,now)
        codes=[r["status"] for r in results]
        for item,result in zip(items,results,strict=True):
            if result['status']!='OK': continue
            add(stream,item,result)
            add(record,item,result)
            live_updates.add(result['symbol'])
    last_fetch=time.monotonic()
    feed_summary=dict(receivedAt=now,total=len(items),counts=dict(Counter(codes)))
    for store in (stream,record):
        for rows in store.values():
            for t in sorted(rows)[:-300]: del rows[t]


def compute(frame, tf):
    step, length = STEPS[tf]*MIN, HISTORY[tf]
    if frame.empty or frame.timestamp.duplicated().any(): raise ValueError('AMBIGUOUS_FILE')
    g = aggregate(frame,STEPS[tf],int(time.time()*1000))
    g = g[g.complete].tail(220+length-1)
    if g.empty: raise ValueError()
    rows = [list(row)+[None] for row in g[['timestamp','open','high','low','close','volume']].itertuples(index=False,name=None)]
    reasons = {}
    ix = []
    x = g[FIELDS[1:]].to_numpy(float)
    for i, row in enumerate(rows):
        if i < length-1: reason = 'WARMUP'
        elif row[0]-rows[i-length+1][0]!=step*(length-1): reason = 'GAP'
        elif not liquid_windows(x[i-length+1:i+1]): reason = 'LOW_LIQUIDITY'
        elif tf!='1m' and tf not in tf_models: reason = 'UNAVAILABLE'
        else:
            ix.append(i)
            continue
        reasons[str(int(row[0]))]=reason
    if not ix: return rows[-220:],reasons
    windows = np.stack([x[i-length+1:i+1] for i in ix])
    times = [rows[i][0] for i in ix]
    with threadpool_limits(limits=1):
        if tf=='1m':
            p,q = model.scores(windows,times)
            d = model.art['model'].predict_proba(features(p,q))
        else:
            z = vectors(windows)
            p,q = [m.predict_proba(z) for m in tf_models[tf]]

    for probs in ((p,q,d) if tf=='1m' else (p,q)):
        if len(probs)!=len(ix) or not all(valid_probabilities(row[None]) for row in probs):
            raise ValueError('INVALID_MODEL_OUTPUT')
    shadow_rows=None
    if tf=="1m" and diagnostics is not None:
        try:
            shadow_rows=diagnostics.score_many([dict(features=w,windowEndTimestamp=t)
                                               for w,t in zip(windows,times)])
        except Exception:
            shadow_rows=[dict(status="UNAVAILABLE") for _ in ix]
    for j,i in enumerate(ix):
        if tf=='1m':
            a,b = int(choice(p[j],model.event_threshold)),int(choice(q[j],model.d['enter']))
            c = int(actions([a],d[j:j+1],model.art['threshold'])[0])
            reason = 'ZERO_VOLUME' if not rows[i][5] else 'NO_TURN' if not a else None if c else 'CONFLICT'
            rows[i][-1] = [a,b,0 if reason else c,p[j].tolist(),q[j].tolist(),d[j].tolist(),reason,times[j]+step]
            if shadow_rows is not None:
                z=shadow_rows[j]
                if z['status']=='OK':z.update(diagnostics.compare(EVENT[a+1],z))
                rows[i][-1].append(z)
        else:
            rows[i][-1] = [int(p[j].argmax())-1,int(q[j].argmax())-1,0,p[j].tolist(),q[j].tolist(),None,'TF',times[j]+step]
    return rows[-220:],reasons

@functools.lru_cache(32)
def history(s,tf):
    if s=='DEMO':
        rng=np.random.default_rng(42)
        n=1440*12
        c=100*np.exp(np.cumsum(rng.normal(0,.002,n)))
        o=np.r_[c[0],c[:-1]]
        frame=pd.DataFrame(dict(timestamp=1704067200000+np.arange(n)*MIN,rd_value=rng.normal(size=n),
            open=o,high=np.maximum(o,c)*1.001,low=np.minimum(o,c)*.999,close=c,volume=rng.uniform(10,100,n)))
    else:
        frame=pd.concat(pd.read_csv(f,usecols=FIELDS) for f in sorted((DATA/'tf_source').glob('*_'+s+'.csv')))
    return compute(frame,tf)

def payload(src,s,tf,raw):
    if src not in ('csv','record','live','archive','demo') or tf not in STEPS:
        return dict(error='Неверный источник или интервал.')
    if src in ('record','live') and tf!='1m':
        return dict(error='API и его запись доступны на интервале 1м.')
    reasons={}
    feed_status=None
    if src=='csv':
        frame=pd.read_csv(io.BytesIO(raw),dtype={'symbol':str},keep_default_na=False,nrows=100001)
        s='CSV'
        if 'symbol' in frame:
            s=str(frame.symbol.iloc[0])
            if frame.symbol.nunique()!=1 or not re.fullmatch('[A-Za-z0-9_-]{1,24}',s): raise ValueError()
        if len(frame)>100000 or frame.timestamp.duplicated().any(): raise ValueError()
        frame=frame[FIELDS].astype(float)
        if not np.isfinite(frame.timestamp).all() or (frame.timestamp<0).any(): raise ValueError()
        bars,reasons=compute(frame,tf)
        symbols=[s]
    elif src in ('record','live'):
        if src=='live': live()
        store=record if src=='record' else stream
        symbols=sorted(store,key=lambda k:-len(store[k]))
        if not symbols:
            if src=='live':
                return dict(code='AWAITING_WINDOW',feed=feed_summary,
                            error='Ожидаем первое подходящее окно. Повторный запрос запланирован.')
            return dict(error='Нет сохранённых ответов для воспроизведения.')
        if s not in store: s=symbols[0]
        bars=[store[s][t] for t in sorted(store[s])]
        if src=='live':
            feed_status='EMPTY' if feed_empty else 'UPDATED' if s in live_updates else 'NO_UPDATE'
    else:
        symbols=archive if src=='archive' else ['DEMO']
        if not symbols: return dict(error='Архив не загружен. Выберите учебные данные.')
        if s not in symbols: s='AKE' if 'AKE' in symbols else symbols[0]
        bars,reasons=history(s,tf)
    return dict(symbol=s,symbols=symbols,bars=bars,reasons=reasons,feedStatus=feed_status,
                feed=feed_summary if src=="live" else None,
                rank=rank_reference if tf=='1m' else None,length=HISTORY[tf],step=STEPS[tf]*MIN,
                thresholds=[float(model.event_threshold),float(model.d['enter']),float(model.art['threshold'])])

def recent_events(store, now=None):
    """Только сохранённые прогнозы. Цена после сигнала никогда не участвует в прогнозе."""
    latest=max((t+MIN for series in store.values() for t in series),default=0)
    anchor=latest if now is None else now
    entries=[]
    for symbol,series in store.items():
        newest=max((t for t in series if t+MIN<=anchor),default=0)
        for t,row in series.items():
            closed=t+MIN
            z=row[6]
            if not (anchor-30*MIN<closed<=anchor and z and row[5]>0):
                continue
            shadow=z[8] if len(z)>8 else {}
            def event(key):
                if shadow.get("status")=="OK" and shadow.get(key) in EVENT:
                    return EVENT.index(shadow[key])-1
                return None
            v2=event("predicted_turn_event")
            if not (z[0] or v2):
                continue
            # Оцениваем только закрытые бары. Пропущенные цены не интерполируем.
            changes=[]
            for j in (1,2,3):
                candle=series.get(t+j*MIN)
                if candle is None or closed+j*MIN>anchor:
                    break
                changes.append(100*(candle[4]/row[4]-1))
            status="complete" if len(changes)==3 else (
                "gap" if newest>t+(len(changes)+1)*MIN or anchor>=closed+5*MIN else "pending")
            entries.append(dict(symbol=symbol,closed=closed,turn=z[0],v2=v2,
                union=event("unionEvent"),agree=event("consensusEvent"),changes=changes,
                status=status))
    return sorted(entries,key=lambda r:(-r["closed"],r["symbol"]))


def screener(source, now):
    """Последний ответ на каждый инструмент, включая отметку свежести."""
    if source=='live':
        live()
        now=time.time_ns()//1000000
        store=stream
    elif source=='record':
        store=record
    elif source=='demo':
        bars,_=history("DEMO","1m")
        store={"DEMO":{row[0]:row for row in bars}}
    else:
        raise ValueError("Источник не поддерживается")
    output=[]
    for symbol,series in store.items():
        end=max((t for t,row in series.items() if row[6] is not None),default=None)
        if end is None:continue
        row=series[end]
        z=row[6]
        shadow=z[8] if len(z)>8 else {}
        ready=shadow.get('status')=='OK'
        def event(key):
            return EVENT.index(shadow[key])-1 if ready and shadow.get(key) in EVENT else None
        closed=int(end+MIN)
        age=max(0,(now-closed)//1000)
        fresh=source=="live" and 0<=now-closed<=120000
        # Не соединяем точки через пропущенную минуту.
        prices=[]
        for j in range(32):
            candle=series.get(end-j*MIN)
            if candle is None:break
            prices.append(candle[4])
        prices.reverse()
        output.append(dict(symbol=symbol,closed=closed,received=int(z[7]),fresh=fresh,
            ageSeconds=int(age) if source=="live" else None,price=row[4],prices=prices,
            change=100*(prices[-1]/prices[0]-1) if len(prices)==32 else None,
            turn=z[0],state=z[1],action=z[2],reason=z[6],
            v2=event("predicted_turn_event"),union=event("unionEvent"),
            agree=event("consensusEvent"),opposite=bool(shadow.get("opposite")),
            liquid=bool(row[5]>0)))
    return dict(source=source,at=now,items=sorted(output,key=lambda r:r["symbol"]),
                recent=recent_events(store,now if source=="live" else None),
                feed=feed_summary if source=="live" else None,hasRecord=bool(record))

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def send(self,data,typ):
        self.send_response(200)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path=urlsplit(self.path)
        host=self.headers.get('Host')
        if host not in (f'127.0.0.1:{PORT}',f'localhost:{PORT}'): return self.send_error(403)
        if self.headers.get('Origin') not in (None,'http://'+host) or self.headers.get('Sec-Fetch-Site')=='cross-site' and path.path=='/data':
            return self.send_error(403)
        if path.path in ('/screener','/screener.js'):
            if self.command!='GET':return self.send_error(405)
            file,kind=('screener.html','text/html') if path.path=='/screener' else ('screener.js','text/javascript')
            return self.send((ROOT/file).read_bytes(),kind)
        if path.path=='/validation':
            return self.send((ROOT/'Validation.html').read_bytes(),'text/html')
        if path.path=='/':
            page=(ROOT/'dashboard.html').read_text(encoding='utf-8')
            link='<a href="/screener">Скринер</a><a href="/validation" target="_blank" rel="noopener">Проверка моделей</a>'
            return self.send(page.replace('</nav>',link+'</nav>',1).encode(),'text/html')
        if path.path=='/dashboard.js': return self.send((ROOT/'dashboard.js').read_bytes(),'text/javascript')
        if path.path!='/data': return self.send_error(404)
        args=dict((k,v[0]) for k,v in parse_qs(path.query).items())
        src=args.get('src') or ('record' if record else 'demo')
        if (self.command=='POST') != (src=='csv'): return self.send_error(405)
        try:
            n=int(self.headers.get('Content-Length',0))
            if n>10000000 or n<0: raise ValueError()
            raw=self.rfile.read(n)
            with lock:
                if args.get('view')=='screener':
                    if src not in ('live','record','demo'):return self.send_error(400)
                    result=screener(src,time.time_ns()//1000000)
                else:
                    result=payload(src,args.get('s'),args.get('tf','1m'),raw)
            data=json.dumps(dict(result,src=src,archive=bool(archive),record=bool(record)),allow_nan=False).encode()
        except FeedAccessError as exc:
            data=json.dumps(dict(error=str(exc),code="SOURCE_ACCESS")).encode()
        except Exception as exc:
            print(type(exc).__name__,flush=True)
            data=json.dumps(dict(error='Поток недоступен. Проверьте подключение и доступ к API.' if src=='live' else 'Нет полных свечей или неверный формат данных. Проверьте интервал и CSV.')).encode()
        self.send(data,'application/json')
    do_POST=do_GET

if __name__=='__main__':
    read_record()
    restore_stream(time.time_ns()//1000000)
    print(f'http://127.0.0.1:{PORT}/',len(record),flush=True)
    ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
