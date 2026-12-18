"""Минутные модели и локальный получатель v1."""
import hashlib
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from ms_feed import ROOT
from ms_features import INPUT_COLUMNS, valid, vector, build_extra

MIN = 60000
CONTRACT = 'model-window-64x6-v1'
VERSION = 'ms-hgb97-107-v1'
EVENT = ['TURN_DOWN','NO_TURN','TURN_UP']
STATE = ['SELL_HOLD','NEUTRAL','BUY_HOLD']

def check(env, item, now):
    if not isinstance(env,dict) or not isinstance(item,dict) or (
        env.get('contractVersion'),env.get('timeframe'),env.get('lookbackSteps'),
        env.get('featureColumns')) != (CONTRACT,'1m',64,INPUT_COLUMNS):
        return 'INVALID_SCHEMA'
    if item.get('state') != 'READY':
        return 'WARMUP' if item.get('state')=='WARMUP' else 'NOT_READY'
    s,t = item.get('symbol'),item.get('windowEndTimestamp')
    if not isinstance(s,str) or not s.strip() or type(t)!=int or t%MIN:
        return 'INVALID_KEY'
    if (item.get('pointsCollected')!=64 or item.get('expectedPoints')!=64 or
        item.get('reason') is not None or item.get('windowStartTimestamp')!=t-63*MIN or
        ('timestamps' in item and item['timestamps']!=list(range(t-63*MIN,t+1,MIN)))):
        return 'GAP'
    if now<t+MIN: return 'NOT_CLOSED'
    if now>t+15*MIN: return 'STALE'
    try:
        w=np.asarray(item['features'])
        if w.shape!=(64,6) or w.dtype.kind not in 'iuf' or not valid(w).all():
            return 'INVALID_FEATURES'
    except (KeyError,ValueError,TypeError,OverflowError):
        return 'INVALID_FEATURES'
    if (w[:,5]==0).sum()>32: return 'LOW_LIQUIDITY'

def choice(p,enter,prev=0,hold=None):
    if prev and p[prev+1]>=hold and p[prev+1]>=p[1-prev]: return prev
    if p[2]>p[0] and p[2]>=enter: return 1
    if p[0]>p[2] and p[0]>=enter: return -1
    return 0

class Engine:
    version=VERSION
    event_threshold=.85
    schema="ms-97-107-v1"
    def __init__(self):
        self.d=joblib.load(ROOT/'artifacts/direction-97.joblib')
        self.e=joblib.load(ROOT/'artifacts/turn/hgb-Общие-turn.joblib')
        assert all(list(m.classes_)==[-1,0,1] for m in (self.e,self.d['model']))
        self.last={}

    def scores(self,windows,times):
        x=np.vstack([vector(w,int(t)) for w,t in zip(windows,times)])[:,self.d['indices']]
        with threadpool_limits(limits=1):
            return (self.e.predict_proba(np.column_stack([x,build_extra(windows)])),
                    self.d['model'].predict_proba(x))

    def predict(self,env,item,now):
        error=check(env,item,now)
        if error: return dict(status=error)
        s,t=item['symbol'],item['windowEndTimestamp']
        last,prev=self.last.get(s,(-1,0))
        if t<=last: return dict(status='DUPLICATE' if t==last else 'OUT_OF_ORDER')
        e,d=self.scores([item['features']],[t])
        a=choice(e[0],self.event_threshold)
        b=choice(d[0],self.d['enter'],prev if t-last==MIN else 0,self.d['hold'])
        self.last[s]=(t,b)
        return dict(status='OK',symbol=s,windowEndTimestamp=t,receivedAt=now,
            ageSeconds=(now-t-MIN)/1000,model_version=self.version,feature_schema_version=self.schema,
            input_contract=CONTRACT,output_contract='ms-mock-v1',timeframe='1m',
            windowCloseTimestamp=t+MIN,createdAt=time.time_ns()//1000000,price=item['features'][-1][4],
            processing_id=hashlib.sha256(f'{s}|1m|{t}|{self.version}'.encode()).hexdigest(),
            predicted_turn_event=EVENT[a+1],event_probabilities=dict(zip(EVENT,e[0])),
            predicted_turn_state=STATE[b+1],state_probabilities=dict(zip(STATE,d[0])),
            paperSide=a if a==b and now-t-MIN<=2*MIN and item['features'][-1][5]>0 else 0)

