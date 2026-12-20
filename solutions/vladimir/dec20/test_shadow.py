"""Вторая модель должна быть воспроизводима и изолирована от решений."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ms_service import Runtime
from ms_shadow import Shadow

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.getenv("MS_MODELS", ROOT / "artifacts"))


@unittest.skipUnless((Path(__file__).parent/"artifacts/release.json").is_file(), "Local weights required")
class Comparison(unittest.TestCase):
    def setUp(self):
        fixture = json.loads((ROOT / "examples.json").read_bytes())
        self.env = fixture["input"]
        self.item = self.env["items"][0]
        self.now = fixture["success"]["receivedAt"]
        self.spec = json.loads((MODELS / "release.json").read_bytes())

    def test_hash_before_deserialization(self):
        self.spec["files"]["candidate-v2.joblib"] = "0"*64
        with patch("ms_shadow.joblib.load") as load:
            with self.assertRaisesRegex(ValueError, "SHADOW_CHECKSUM"):
                Shadow(MODELS, self.spec)
            load.assert_not_called()

    def test_comparison_preserves_decision(self):
        outputs = []
        for flag in ("0", "1"):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MS_SHADOW=flag):
                rt = Runtime(MODELS, Path(tmp), "decision")
                try:
                    self.assertTrue(rt.ready, rt.error)
                    result = rt.predict(self.env, self.item, self.now)
                    self.assertEqual(result["status"], "OK")
                    self.assertEqual("shadow" in result, flag=="1")
                    outputs.append(result)
                    if flag=="1":
                        self.assertEqual(result["shadow"]["status"], "OK")
                        self.assertNotIn("signal", result["shadow"])
                        self.assertEqual(rt.stored_result(self.item["symbol"],
                            self.item["windowEndTimestamp"])["result"],result)
                        self.item["symbol"]="SECOND"
                        with patch.object(rt.shadow, "score", side_effect=ValueError()):
                            failed = rt.predict(self.env,self.item,self.now)
                        self.assertEqual(failed["shadow"], {"status":"UNAVAILABLE"})
                        self.assertEqual(failed["status"],"OK")
                finally:
                    rt.close()
        for key in ("decision","processing_id","paperSide","ruleSide","signal",
                    "predicted_turn_event","predicted_turn_state"):
            self.assertEqual(outputs[0][key],outputs[1][key])

    def test_no_volume(self):
        self.item["features"][-1][5] = 0
        result = Shadow(MODELS, self.spec).score(self.item)
        self.assertFalse(result["lastVolumePositive"])
        self.assertEqual(result["predicted_turn_event"],"NO_TURN")
        self.assertEqual(result["predicted_turn_state"],"NEUTRAL")

    def test_event_rules(self):
        names = ["TURN_DOWN", "NO_TURN", "TURN_UP"]
        for first in (-1,0,1):
            for other in (-1,0,1):
                for allowed in (False,True):
                    result = Shadow.compare(names[first+1],dict(
                        predicted_turn_event=names[other+1], lastVolumePositive=allowed))
                    union = (first or other) if allowed and first*other>=0 else 0
                    self.assertEqual(result["unionEvent"],names[1+union])
                    self.assertEqual(result["consensusEvent"],names[1+first] if allowed and first==other else names[1])
                    self.assertEqual(result["opposite"],allowed and first*other<0)

    def test_batch_parity_and_bad_rows(self):
        from copy import deepcopy
        from contextlib import closing
        import numpy as np
        a, b = deepcopy(self.item), deepcopy(self.item)
        a["symbol"], b["symbol"] = "FIRST", "SECOND"
        b["features"][-1][5] = 0
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MS_SHADOW="1"):
            with closing(Runtime(MODELS,Path(tmp),"decision")) as rt:
                self.assertTrue(rt.ready,rt.error)
                with patch.object(rt.model,"scores",wraps=rt.model.scores) as calls:
                    rows = rt.predict_many(self.env,[a, {}, b, a],self.now)
                    self.assertEqual(calls.call_count,1)
                self.assertEqual([r["status"] for r in rows],["OK","NOT_READY","OK","DUPLICATE"])
                for result,item in zip((rows[0],rows[2]),(a,b)):
                    single = rt.predict(self.env,dict(item,symbol=item["symbol"]+"_single"),self.now)
                    for key in ("predicted_turn_event","predicted_turn_state","paperSide","ruleSide","decision"):
                        self.assertEqual(single[key],result[key])
                    for key in ("event_probabilities","state_probabilities","decision_probabilities"):
                        np.testing.assert_allclose(list(single[key].values()),list(result[key].values()),atol=1e-5)
                    for key in ("unionEvent","consensusEvent","opposite","predicted_turn_state"):
                        self.assertEqual(single["shadow"][key],result["shadow"][key])
                with patch.object(rt.shadow,"score_many",side_effect=RuntimeError()):
                    failed=rt.predict_many(self.env,[dict(a,symbol="C"),dict(b,symbol="D")],self.now)
                    self.assertTrue(all(z["status"]=="OK" and z["shadow"]["status"]=="UNAVAILABLE" for z in failed))

    def test_dashboard_live_batch(self):
        import dashboard
        from contextlib import closing
        from copy import deepcopy
        other = deepcopy(self.item)
        other["symbol"]="TEST-TWO"
        env=dict(self.env,items=[self.item,other])
        with tempfile.TemporaryDirectory() as state, patch.dict(os.environ, MS_SHADOW="1"):
            with closing(Runtime(MODELS,Path(state),"decision")) as rt, \
                 patch.object(dashboard,"live_runtime",rt), \
                 patch.object(dashboard,"stream",{}), \
                 patch.object(dashboard,"last_fetch",0), \
                 patch.object(dashboard,"live_updates",set()), \
                 patch.object(dashboard,"feed_empty",True), \
                 patch.object(dashboard,"snapshot",return_value=(self.now,env)):
                data=dashboard.payload("live","TEST-TWO","1m",None)
                self.assertEqual(data["feedStatus"],"UPDATED")
                self.assertEqual(data["bars"][-1][6][8]["status"],"OK")
                dashboard.last_fetch=0
                repeat=dashboard.payload("live","TEST-TWO","1m",None)
                self.assertEqual(repeat["feedStatus"],"NO_UPDATE")
                self.assertEqual(data["bars"],repeat["bars"])

    def test_no_future_inputs_without_archive(self):
        import pandas as pd
        import numpy as np
        from ms_v2_data import INPUT_COLUMNS, part
        a=np.array(self.item["features"],dtype=float)
        f=pd.DataFrame(np.vstack([a,a,a]),columns=INPUT_COLUMNS)
        f["symbol"]="TEST"
        f["timestamp"]=60000*np.arange(len(f))
        d,x=part(f)
        k=min(32,len(d)-1)
        f.loc[f.timestamp>d.t.iloc[k],["open","high","low","close"]]*=1.2
        _,after=part(f)
        np.testing.assert_array_equal(x[:k+1],after[:k+1])
        self.assertFalse(np.array_equal(x[k+1:],after[k+1:]))
