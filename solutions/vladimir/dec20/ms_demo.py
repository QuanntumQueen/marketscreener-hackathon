"""Локальная демонстрация. Состояние восстанавливается из исходных снимков."""
import json
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from ms_engine import Engine, MIN
from ms_feed import ROOT, DATA, snapshot

class Replay:
    def __init__(self,model=None):
        self.model=model if model is not None else Engine()
        self.prefix='' if self.model.version==Engine.version else 'ensemble-'
        if self.model.version.startswith('ms-decision-'): self.prefix='decision-'
        self.seen=set()
        self.count=Counter()
        self.positions={}
        self.deals=[]
        self.latest={}
        self.receipts=[]
        self.first={}
        self.revisions=set()
        self.ages=[]

    def accept(self,env,now):
        for item in env.get('items',[]):
            try:
                result=self.model.predict(env,item,now)
            except Exception:
                self.count['MODEL_ERROR']+=1
                continue
            self.count[result['status']]+=1
            if result['status']!='OK': continue
            s,t=result['symbol'],result['windowEndTimestamp']
            self.ages.append(result['ageSeconds'])
            for j,row in enumerate(item['features']):
                key=(s,t+(j-63)*MIN)
                if self.first.setdefault(key,row[0])!=row[0]: self.revisions.add(key)
            price=item['features'][-1][4]
            result['price']=price
            self.latest[s]=result
            self.receipts.append(result)
            # Сделки только по наблюдаемой позднее минуте с ненулевым объёмом.
            pos=self.positions.get(s)
            if pos:
                if t>pos['target']:
                    self.count['MISSED_FILL']+=1
                    del self.positions[s]
                elif t==pos['target']:
                    if not item['features'][-1][5] or result['ageSeconds']>120:
                        self.count['MISSED_FILL']+=1
                        del self.positions[s]
                    elif 'entry' not in pos:
                        pos.update(entry=price,target=t+10*MIN)
                    else:
                        self.deals.append(dict(symbol=s,exit=t,net=pos['side']*(price/pos['entry']-1)-.0012))
                        del self.positions[s]
                continue
            if result['paperSide']:
                self.positions[s]=dict(side=result['paperSide'],target=(now//MIN+1)*MIN)

    def update(self):
        for path in sorted(DATA.glob('[0-9]*.json')):
            if path in self.seen: continue
            self.accept(json.loads(path.read_bytes()),int(path.stem))
            self.seen.add(path)
        status=dict(model=self.model.version,snapshots=len(self.seen),counts=self.count,positions=self.positions,
                    deals=self.deals,revisedRD=len(self.revisions),observedBars=len(self.first),
                    latest=list(self.latest.values()),asof=max((int(p.stem) for p in self.seen),default=0))
        for name,value in [('live',status),('receipts',self.receipts)]:
            name=self.prefix+name
            tmp=DATA/(name+'.tmp')
            tmp.write_text(json.dumps(value,allow_nan=False),encoding='utf8')
            tmp.replace(DATA/(name+'.json'))
        return status

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url=self.path.split('?')[0]
        if url=='/':
            page={'decision-':'Decision.html','ensemble-':'Stack.html','':'MarketScreener.html'}
            content=(ROOT/page[self.server.replay.prefix]).read_bytes()
            mime='text/html; charset=utf-8'
        elif url=='/live':
            if time.monotonic() >= self.server.next_check:
                self.server.next_check=time.monotonic()+35
                newest=max((int(p.stem) for p in DATA.glob('[0-9]*.json')),default=0)
                if time.time()*1000-newest>35000:
                    try:
                        snapshot()
                    except Exception as exc:
                        self.server.replay.count['FETCH_ERROR']+=1
                        if isinstance(exc,RuntimeError) and exc.args[0]<500:
                            self.server.next_check=float('inf')
            content=json.dumps(self.server.replay.update()).encode()
            mime='application/json'
        else: return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path!='/predict': return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=2000000: raise ValueError()
            env=json.loads(self.rfile.read(n))
            if not isinstance(env,dict) or not isinstance(env.get('items'),list): raise ValueError()
            now=time.time_ns()//1000000
            answers=[self.server.mock.predict(env,i,now) for i in env['items']]
            content=json.dumps(answers,allow_nan=False).encode()
        except (ValueError,TypeError): return self.send_error(400)
        except Exception: return self.send_error(500)
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.end_headers()
        self.wfile.write(content)

if __name__=='__main__':
    import sys
    DATA.mkdir(exist_ok=True)
    if '--decision' in sys.argv:
        from ms_decision import Decision as Profile
    elif '--stack' in sys.argv:
        from ms_stack import Stack as Profile
    else:
        Profile=Engine
    replay=Replay(Profile())
    status=replay.update()
    print({k:v for k,v in status.items() if k!='latest'},flush=True)
    if '--serve' in sys.argv:
        server=HTTPServer(('127.0.0.1',8769 if '--decision' in sys.argv else 8768 if '--stack' in sys.argv else 8767),Handler)
        server.next_check=0
        server.replay=replay
        server.mock=Profile()
        server.serve_forever()
