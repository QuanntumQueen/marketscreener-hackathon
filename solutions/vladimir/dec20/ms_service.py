"""Локальный HTTP-получатель. Никаких внешних отправок."""
import json,os,sqlite3,time,hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from ms_feed import ROOT
from ms_engine import check,CONTRACT,MIN,valid_symbol

def log(event,**fields):
    print(json.dumps(dict(time_ms=time.time_ns()//1000000,event=event,**fields)),flush=True)

def load_models(folder,profile):
    from ms_stack import Stack
    from ms_decision import Decision
    spec=json.loads((folder/'release.json').read_bytes())
    if spec['schema']!=CONTRACT or spec['release']!=os.getenv('MS_RELEASE','2026.12.20'):
        raise ValueError('VERSION')
    for name in ['dec20.joblib','decision.joblib','tf.joblib']:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=spec['files'][name]:
            raise ValueError('CHECKSUM')
    if profile=='decision':
        model=Decision(folder/'decision.joblib',folder/'dec20.joblib')
    elif profile=='stack':
        model=Stack(folder/'dec20.joblib')
    else: raise ValueError('PROFILE')
    if model.version!=spec[profile] or len(model.bundles)!=2:
        raise ValueError('VERSION')
    fixture=json.loads((ROOT/'examples.json').read_bytes())
    env=fixture['input']
    result=model.predict(env,env['items'][0],fixture['success']['receivedAt'])
    model.last.clear()
    if result['status']!='OK': raise ValueError('SELFTEST')
    from ms_tf import load_tf
    tf=load_tf(folder/'tf.joblib')
    if tf['version']!=spec['tf']: raise ValueError('VERSION')
    return model,tf,spec

class Runtime:
    def __init__(self,folder,state,profile):
        self.profile=profile
        self.ready=False
        self.error='LOADING'
        self.db=None
        self.shadow=None
        try:
            self.model,self.tf,self.spec=load_models(folder,profile)
            if os.getenv('MS_SHADOW')=='1':
                from ms_shadow import Shadow
                self.shadow=Shadow(folder,self.spec)
            state.mkdir(parents=True,exist_ok=True)
            self.db=sqlite3.connect(state/'inference.sqlite',timeout=10,check_same_thread=False)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('CREATE TABLE IF NOT EXISTS delivered (id TEXT PRIMARY KEY, version TEXT, symbol TEXT, stamp INTEGER, payload TEXT)')
            self.db.execute('CREATE INDEX IF NOT EXISTS history ON delivered(version,symbol,stamp)')
            from ms_tf import initialize
            initialize(self.db)
            self.db.commit()
            self.ready=True
            self.error=None
        except Exception as exc:
            self.error=str(exc) if str(exc) in ('VERSION','CHECKSUM','PROFILE','SELFTEST') else type(exc).__name__
        log('startup',ready=self.ready,profile=profile,error=self.error)

    def close(self):
        if self.db: self.db.close()

    def predict(self,env,item,now):
        return self.predict_many(env,[item],now)[0]

    def stored_result(self,symbol,stamp):
        """Чтение сохранённого ответа только для текущей версии модели 1m."""
        row=self.db.execute(
            'SELECT payload FROM delivered WHERE version=? AND symbol=? AND stamp=?',
            (self.model.version,symbol,stamp)).fetchone()
        if row is None:
            return {'status':'NOT_FOUND'}
        return {'status':'STORED','result':json.loads(row[0])}

    def _batch_scores(self,env,items,now):
        """Считаем разные инструменты вместе. Порядок записи остаётся входным."""
        if len(items)<2 or not hasattr(self.model,"bundles"):
            return {}
        selected=[]
        for i,item in enumerate(items):
            if check(env,item,now): continue
            prev=self.db.execute('SELECT max(stamp) FROM delivered WHERE version=? AND symbol=?',
                (self.model.version,item["symbol"])).fetchone()[0]
            if prev is None or item["windowEndTimestamp"]>prev:
                selected.append(i)
        if len(selected)<2:
            return {}
        rows=[items[i] for i in selected]
        event,state=self.model.scores([a["features"] for a in rows],
                                      [a["windowEndTimestamp"] for a in rows])
        if len(event)!=len(rows) or len(state)!=len(rows):
            raise ValueError("BATCH_SHAPE")
        diagnostics=[None]*len(rows)
        if self.shadow is not None:
            try:
                diagnostics=self.shadow.score_many(rows)
                if len(diagnostics)!=len(rows): raise ValueError("SHADOW_SHAPE")
            except Exception:
                diagnostics=[None]*len(rows)
        return {i:((event[j:j+1],state[j:j+1]),diagnostics[j]) for j,i in enumerate(selected)}

    def predict_many(self,env,items,now):
        # Один HTTP-ответ — одна транзакция. При сбое в конце пакета повтор
        # не должен потерять ответы ранее обработанных элементов.
        started=time.monotonic_ns()
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            prepared=self._batch_scores(env,items,now)
            results=[self._predict(env,item,now,prepared.get(i)) for i,item in enumerate(items)]
            # Первый прогноз пакета ждёт остальных. По истечении двух минут
            # оставляем прогноз на t, но снимаем действие и в ответе, и в журнале.
            finished=now+(time.monotonic_ns()-started)//1_000_000
            for result in results:
                if result['status']!='OK': continue
                age=finished-result['windowCloseTimestamp']
                if age<=2*MIN or not (result['paperSide'] or result.get('ruleSide')):
                    continue
                result.update(paperSide=0,skip_reason='LATE',ageAtBatchEndSeconds=age/1000)
                if 'decision' in result:
                    result.update(ruleSide=0,signal=None,decision='NO_SIGNAL')
                self.db.execute('UPDATE delivered SET payload=? WHERE id=?',
                    (json.dumps(result,allow_nan=False),result['processing_id']))
            return results

    def _predict(self,env,item,now,prepared=None):
        err=check(env,item,now)
        if err: return {'status':err}
        s,t=item['symbol'],item['windowEndTimestamp']
        v=self.model.version
        from ms_tf import ingest
        prev=self.db.execute('SELECT max(stamp) FROM delivered WHERE version=? AND symbol=?',(v,s)).fetchone()[0]
        if prev is not None and t<=prev:
            return {'status':'DUPLICATE' if t==prev else 'OUT_OF_ORDER'}
        self.model.last.clear()
        result=(self.model.predict(env,item,now) if prepared is None
                else self.model.predict(env,item,now,prepared[0]))
        if result['status']!='OK': return result
        if self.shadow is not None:
            try:
                shadow=(prepared[1] if prepared is not None and prepared[1] is not None
                        else self.shadow.score(item))
                shadow.update(self.shadow.compare(result["predicted_turn_event"],shadow))
                # Отказ кандидата или нечисловые вероятности не срывают основной ответ.
                json.dumps(shadow,allow_nan=False)
                result['shadow']=shadow
            except Exception:
                result['shadow']={'status':'UNAVAILABLE'}
        ingest(self.db,s,[(t+(j-63)*MIN,*r) for j,r in enumerate(item['features'])],now)
        self.db.execute('INSERT INTO delivered VALUES (?,?,?,?,?)',
            (result['processing_id'],v,s,t,json.dumps(result,allow_nan=False)))
        return result

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self,*args): pass
    def send_json(self,code,body):
        raw=json.dumps(body,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        rt=self.server.rt
        if self.path=='/health': return self.send_json(200,{'status':'alive'})
        if self.path=='/ready':
            return self.send_json(200 if rt.ready else 503,dict(ready=rt.ready,error=rt.error,
               shadow=rt.shadow is not None,
               profile=rt.profile,version=rt.model.version if rt.ready else None,
               release=rt.spec['release'] if rt.ready else None,
               timeframes=list(rt.tf['models']) if rt.ready else []))
        self.send_json(404,{'status':'UNKNOWN_ROUTE'})
    def do_POST(self):
        rt=self.server.rt
        if self.path not in ('/predict','/timeframe','/result'): return self.send_json(404,{'status':'UNKNOWN_ROUTE'})
        if not rt.ready: return self.send_json(503,{'status':'NOT_READY'})
        start=time.monotonic()
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=2000000: return self.send_json(413,{'status':'INVALID_SIZE'})
            raw=self.rfile.read(n)
            if len(raw)!=n: raise ValueError()
            env=json.loads(raw)
            if not isinstance(env,dict): raise ValueError()
            if self.path=='/result':
                stamp=env.get('windowEndTimestamp')
                if (set(env)!={'symbol','windowEndTimestamp'} or not valid_symbol(env['symbol'])
                    or type(stamp) is not int or not 0<=stamp<2**63 or stamp%MIN):
                    raise ValueError()
            elif self.path=='/timeframe':
                from ms_tf import online,STEPS
                if not valid_symbol(env.get('symbol')) or env.get('timeframe') not in STEPS: raise ValueError()
            elif not isinstance(env.get('items'),list) or len(env['items'])>256: raise ValueError()
        except (ValueError,TypeError,OverflowError,RecursionError):
            return self.send_json(400,{'status':'BAD_INPUT'})
        except (TimeoutError,ConnectionError):
            self.close_connection=True
            return
        try:
            now=time.time_ns()//1000000
            if self.path=='/result':
                results=[rt.stored_result(env['symbol'],stamp)]
            elif self.path=='/timeframe':
                results=[online(rt.db,rt.tf,env['symbol'],env['timeframe'],now)]
            else:
                results=rt.predict_many(env,env['items'],now)
        except Exception as ex:
            log('failure',error=type(ex).__name__)
            return self.send_json(503,{'status':'INFERENCE_FAILED'})
        try:
            self.send_json(200,results)
            log('inference',route=self.path,count=len(results),ok=sum(r['status']=='OK' for r in results),
                statuses=sorted({r['status'] for r in results}),elapsed_ms=round((time.monotonic()-start)*1000,1))
        except (TimeoutError,ConnectionError):
            log('client_disconnected',route=self.path)

if __name__=='__main__':
    runtime=Runtime(Path(os.getenv('MS_MODELS',ROOT/'artifacts')),
        Path(os.getenv('MS_STATE',ROOT/'private_live/service')),os.getenv('MS_PROFILE','decision'))
    server=HTTPServer((os.getenv('MS_BIND','127.0.0.1'),int(os.getenv('MS_PORT','8770'))),Handler)
    server.rt=runtime
    try: server.serve_forever()
    finally: runtime.close();server.server_close()
