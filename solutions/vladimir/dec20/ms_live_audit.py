"""Сверка первых снимков с последующими минутами без подмены значений."""
import json
import numpy as np
from ms_feed import DATA
from ms_demo import Replay
from ms_stack import Stack
from ms_engine import MIN

def audit():
    replay=Replay(Stack())
    paths=sorted(DATA.glob('[0-9]*.json'))
    prices={}
    for path in paths:
        env=json.loads(path.read_bytes())
        replay.accept(env,int(path.stem))
        for item in env['items']:
            if item.get('state')=='READY':
                prices.setdefault((item['symbol'],item['windowEndTimestamp']),item['features'][-1][4])
    times=sorted(set(t for _,t in prices))
    result=dict(model=replay.model.version,snapshots=len(paths),counts=dict(replay.count),
        first_received=int(paths[0].stem),last_received=int(paths[-1].stem),unique_minutes=len(times),
        symbols=len(replay.latest),revised_rd=len(replay.revisions),observed=len(replay.first),
        median_age_s=float(np.median(replay.ages)),p95_age_s=float(np.quantile(replay.ages,.95)),
        candidates=sum(int(p['paperSide']!=0) for p in replay.receipts),
        pending=len(replay.positions),closed=len(replay.deals),
        mean_bp=float(np.mean([d['net'] for d in replay.deals])*10000) if replay.deals else None)
    (DATA/'online.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__': audit()
