"""Decision 1m. Прогнозы двух ансамблей поступают из одного закрытого окна."""
import hashlib
import time
import joblib
import numpy as np
from ms_engine import EVENT,STATE,MIN,ROOT,choice
from ms_stack import Stack,STACK

VERSION='ms-decision-1m-v1'
FILE=ROOT/'artifacts/decision.joblib'
ACTIONS=['SELL','NO_SIGNAL','BUY']

def features(event,state):
    x=np.column_stack([event,state]).astype(float)
    if x.shape[1]!=6 or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
        raise ValueError('INVALID_PROBABILITIES')
    if not np.allclose(x.reshape(-1,3).sum(1),1,atol=1e-6):
        raise ValueError('INVALID_SUM')
    # Логарифмы отношений к нейтральному классу и совпадение оценок по знаку.
    logs=np.log(np.clip(x,1e-6,1))
    return np.column_stack([x,logs[:,[0,2,3,5]]-logs[:,[1,1,4,4]],x[:,0]*x[:,3],x[:,2]*x[:,5]])

def actions(event_sign,prob,threshold):
    side=np.asarray(event_sign,dtype=int)
    strongest=np.where(prob[:,2]>prob[:,0],1,np.where(prob[:,0]>prob[:,2],-1,0))
    return np.where((side==strongest)&(prob[np.arange(len(side)),side+1]>=threshold),side,0)

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Decision(Stack):
    version=VERSION
    def __init__(self,path=FILE,stack=STACK):
        self.art=joblib.load(path)
        if (self.art['version']!=VERSION or self.art['base']!=Stack.version or
            self.art['sha256']!=checksum(stack) or list(self.art['model'].classes_)!=[-1,0,1]):
            raise ValueError('INCOMPATIBLE_MODEL')
        super().__init__(stack)

    def predict(self,env,item,now,precomputed=None):
        symbol=item.get('symbol') if isinstance(item,dict) else None
        previous=self.last.get(symbol) if isinstance(symbol,str) else None
        base=super().predict(env,item,now,precomputed)
        if base['status']!='OK': return base
        s,t=base['symbol'],base['windowEndTimestamp']
        p=np.array([[base['event_probabilities'][k] for k in EVENT]])
        q=np.array([[base['state_probabilities'][k] for k in STATE]])
        try:
            prob=self.art['model'].predict_proba(features(p,q))
            if prob.shape!=(1,3) or (prob<0).any() or not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1):
                raise ValueError('INVALID_DECISION')
            sign=EVENT.index(base['predicted_turn_event'])-1
            side=int(actions([sign],prob,self.art['threshold'])[0])
        except Exception:
            if previous is None: self.last.pop(s,None)
            else: self.last[s]=previous
            return {'status':'DECISION_ERROR'}
        reason=None
        if base['ageSeconds']>120: reason='LATE'
        elif item['features'][-1][5]<=0: reason='ZERO_VOLUME'
        elif not sign: reason='NO_TURN'
        elif not side: reason='BELOW_THRESHOLD_OR_CONFLICT'
        if reason: side=0
        base.update(output_contract='ms-decision-result-v1',base_model_version=Stack.version,
                    event_available_ms=base['createdAt'],state_available_ms=base['createdAt'],
                    ruleSide=base['paperSide'],paperSide=side,decision=ACTIONS[side+1],
                    signal=ACTIONS[side+1] if side else None,skip_reason=reason,
                    decision_probabilities=dict(zip(ACTIONS,prob[0])),
                    decision_threshold=self.art['threshold'],createdAt=time.time_ns()//1000000)
        return base
