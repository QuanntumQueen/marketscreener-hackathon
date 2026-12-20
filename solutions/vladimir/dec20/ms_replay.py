"""Воспроизведение локального сервиса из доверенных результатов ms_capture_eval.py.

Восстановленные пакеты группируются по времени свечи. Сетевой обмен и
задержка внешнего исполнителя в длительность обработки не входят.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import os

import joblib
import numpy as np
import pandas as pd

from ms_compare_dec import predict, load_frozen
from ms_engine import EVENT, MIN, ROOT, STATE
from ms_service import Runtime


def replay(paths):
    model, candidate = load_frozen()
    expected = pd.concat([predict(p, model, candidate) for p in paths], ignore_index=True)
    records = [joblib.load(p) for p in paths]
    raw = pd.concat([d for d,w in records], ignore_index=True)
    windows = np.vstack([w for d,w in records])
    if expected.duplicated(["symbol","t"]).any() or "received" not in raw:
        raise ValueError("Нужны уникальные наблюдения с временем первого получения")
    if not np.isfinite(raw.received).all() or (raw.received < raw.t + MIN).any():
        raise ValueError("Неверное время получения")
    env = json.loads((ROOT / "examples.json").read_bytes())["input"]
    rows = []
    with tempfile.TemporaryDirectory() as state, patch.dict(os.environ, MS_SHADOW="1"):
        with closing(Runtime(ROOT/"artifacts", Path(state), "decision")) as rt:
            if not rt.ready:
                raise RuntimeError(rt.error)
            for t, part in raw.groupby("t"):
                now = int(part.received.max())
                items = [dict(symbol=r.symbol, state="READY", pointsCollected=64, expectedPoints=64,
                              windowStartTimestamp=int(t-63*MIN), windowEndTimestamp=int(t),
                              features=windows[r.Index].tolist()) for r in part.itertuples()]
                env.update(generatedAt=now, items=items)
                start = time.perf_counter()
                batch = rt.predict_many(env, items, now)
                elapsed = time.perf_counter()-start
                for i,z in zip(part.index, batch, strict=True):
                    if z["status"]!="OK":
                        raise RuntimeError(z["status"])
                    record = expected.loc[i]
                    observed = (z["predicted_turn_event"], z["shadow"]["predicted_turn_event"],
                                z["shadow"]["unionEvent"], z["shadow"]["consensusEvent"])
                    targets = (record.v1_turn, record.v2_turn if record.active else 0,
                               record.turn_union if record.active else 0, record.turn_agree if record.active else 0)
                    if observed != tuple(EVENT[int(k)+1] for k in targets):
                        raise RuntimeError(f"Расхождение на строке {i}")
                    if (z["predicted_turn_state"]!=STATE[int(record.v1_state)+1] or
                        z["shadow"]["predicted_turn_state"]!=STATE[int(record.v2_state if record.active else 0)+1]):
                        raise RuntimeError(f"Расхождение направления на строке {i}")
                    if now-t-MIN<=2*MIN and z.get("skip_reason")!="LATE":
                        for key,expected_side in (("paperSide",record.decision),("ruleSide",record.rule)):
                            if z[key] != (expected_side if record.active else 0):
                                raise RuntimeError(f"Расхождение {key} на строке {i}")
                    if rt.stored_result(raw.symbol[i], int(t))["result"] != z:
                        raise RuntimeError("Ответ не воспроизводится из журнала")
                budget = (t+2*MIN-now)/1000
                rows.append([len(items),elapsed,budget,elapsed<budget])
    return pd.DataFrame(rows,columns=["windows","seconds","budget","within"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs",nargs="+",type=Path)
    result=replay(cli.parse_args().inputs)
    print("Окон",result.windows.sum(),"Пакетов",len(result),"До следующего закрытия",result.within.sum())
    print(result.seconds.describe(percentiles=[.5,.95,.99]).round(4))
