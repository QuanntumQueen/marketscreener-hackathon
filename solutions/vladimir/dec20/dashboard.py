"""Local MarketScreener viewer."""
import json, time, io, re, threading, functools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from ms_feed import ROOT, DATA, snapshot
from ms_tf import STEPS, HISTORY, FIELDS, aggregate, vectors, load_tf, threadpool_limits
from ms_engine import EVENT, STATE, MIN, choice
from ms_decision import Decision, actions, features
import pandas as pd
import numpy as np

lock = threading.Lock()
model = Decision()
tf_models = load_tf(ROOT/'artifacts/tf.joblib')['models']
archive = sorted({f.stem.split('_')[-1] for f in (DATA/'tf_source').glob('*.csv') if re.fullmatch('[A-Z0-9]+', f.stem.split('_')[-1])})
record, stream = {}, {}
last_fetch = 0

def add(store, item, result=None):
    rows = store.setdefault(item['symbol'], {})
    end = item['windowEndTimestamp']
    for i, (_,o,h,l,c,v) in enumerate(item['features']):
        t = end-(63-i)*MIN
        rows.setdefault(t, [t,o,h,l,c,v,None])
    if result and result['status']=='OK' and not rows[end][-1]:
        r = result
        rows[end][-1] = [EVENT.index(r['predicted_turn_event'])-1, STATE.index(r['predicted_turn_state'])-1,
            r['paperSide'], *[list(r[k].values()) for k in ('event_probabilities','state_probabilities','decision_probabilities')],
            r['skip_reason'],r['receivedAt']]

def read_record():
    path = DATA/'decision-receipts.json'
    if not path.exists(): return
    for r in json.loads(path.read_bytes()):
        f = DATA/(str(r['receivedAt'])+'.json')
        if not f.exists(): continue
        for item in json.loads(f.read_bytes())['items']:
            if item['symbol']==r['symbol'] and item.get('windowEndTimestamp')==r['windowEndTimestamp']:
                add(record,item,r)

def live():
    global last_fetch
    if time.time()-last_fetch>30:
        now,env = snapshot()
        for item in env['items']:
            if item['state']=='READY':
                add(stream,item,model.predict(env,item,now))
        last_fetch=time.time()
        for rows in stream.values():
            for t in sorted(rows)[:-300]: del rows[t]

def compute(frame, tf):
    step, length = STEPS[tf]*MIN, HISTORY[tf]
    g = aggregate(frame,STEPS[tf],int(time.time()*1000))
    g = g[g.complete].tail(220+length-1)
    if g.empty: raise ValueError()
    rows = [list(row)+[None] for row in g[['timestamp','open','high','low','close','volume']].itertuples(index=False,name=None)]
    ix = [i for i in range(length-1,len(rows)) if rows[i][0]-rows[i-length+1][0]==step*(length-1)]
    if not ix: return rows[-220:]
    x = g[FIELDS[1:]].to_numpy(float)
    windows = np.stack([x[i-length+1:i+1] for i in ix])
    times = [rows[i][0] for i in ix]
    with threadpool_limits(limits=1):
        if tf=='1m':
            p,q = model.scores(windows,times)
            d = model.art['model'].predict_proba(features(p,q))
        elif tf in tf_models:
            z = vectors(windows)
            p,q = [m.predict_proba(z) for m in tf_models[tf]]
        else: return rows[-220:]
    for j,i in enumerate(ix):
        if tf=='1m':
            a,b = int(choice(p[j],model.event_threshold)),int(choice(q[j],model.d['enter']))
            c = int(actions([a],d[j:j+1],model.art['threshold'])[0])
            reason = 'ZERO_VOLUME' if not rows[i][5] else 'NO_TURN' if not a else None if c else 'CONFLICT'
            rows[i][-1] = [a,b,0 if reason else c,p[j].tolist(),q[j].tolist(),d[j].tolist(),reason,times[j]+step]
        else:
            rows[i][-1] = [int(p[j].argmax())-1,int(q[j].argmax())-1,0,p[j].tolist(),q[j].tolist(),None,'TF',times[j]+step]
    return rows[-220:]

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
    if tf not in STEPS: raise ValueError()
    if src=='csv':
        frame=pd.read_csv(io.BytesIO(raw),dtype={'symbol':str},keep_default_na=False,nrows=100001)
        s='CSV'
        if 'symbol' in frame:
            s=str(frame.symbol.iloc[0])
            if frame.symbol.nunique()!=1 or not re.fullmatch('[A-Za-z0-9_-]{1,24}',s): raise ValueError()
        if len(frame)>100000 or frame.timestamp.duplicated().any(): raise ValueError()
        bars=compute(frame[FIELDS].astype(float),tf)
        symbols=[s]
    elif src in ('record','live'):
        if src=='live': live()
        store=record if src=='record' else stream
        symbols=sorted(store,key=lambda k:-len(store[k]))
        if not symbols: return dict(error='Нет готовых окон API. Откройте запись или повторите позже.')
        if s not in store: s=symbols[0]
        bars=[store[s][t] for t in sorted(store[s])]
    else:
        symbols=archive if src=='archive' else ['DEMO']
        if s not in symbols: s='AKE' if 'AKE' in symbols else symbols[0]
        bars=history(s,tf)
    return dict(symbol=s,symbols=symbols,bars=bars,length=HISTORY[tf],step=STEPS[tf]*MIN,
                thresholds=[float(model.event_threshold),float(model.d['enter']),float(model.art['threshold'])])

class Handler(BaseHTTPRequestHandler):
    def send(self,data,typ):
        self.send_response(200)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path=urlsplit(self.path)
        if self.headers.get('Host') not in ('127.0.0.1:8780','localhost:8780'): return self.send_error(403)
        if path.path=='/': return self.send((ROOT/'dashboard.html').read_bytes(),'text/html')
        if path.path=='/dashboard.js': return self.send((ROOT/'dashboard.js').read_bytes(),'text/javascript')
        if path.path!='/data': return self.send_error(404)
        args=dict((k,v[0]) for k,v in parse_qs(path.query).items())
        src=args.get('src') or ('record' if record else 'demo')
        try:
            n=int(self.headers.get('Content-Length',0))
            if n>10000000 or n<0: raise ValueError()
            raw=self.rfile.read(n)
            with lock: result=payload(src,args.get('s'),args.get('tf','1m'),raw)
            data=json.dumps(dict(result,src=src,archive=bool(archive),record=bool(record)),allow_nan=False).encode()
        except Exception as exc:
            print(type(exc).__name__,flush=True)
            data=json.dumps(dict(error='Поток недоступен. Проверьте подключение и доступ к API.' if src=='live' else 'Нет полных свечей или неверный формат данных. Проверьте интервал и CSV.')).encode()
        self.send(data,'application/json')
    do_POST=do_GET

if __name__=='__main__':
    read_record()
    print('http://127.0.0.1:8780/',len(record),flush=True)
    ThreadingHTTPServer(('127.0.0.1',8780),Handler).serve_forever()
