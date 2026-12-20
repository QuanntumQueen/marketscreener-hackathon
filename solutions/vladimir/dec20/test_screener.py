"""Проверки скринера, пересечений дней и определения движения."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
from ms_engine import MIN
from ms_holdout import purge35, mix_votes, virtual


class ArchiveChecks(unittest.TestCase):
    def test_purge_both_ends(self):
        seen=pd.DataFrame(dict(symbol=["ONE"],t=[100*MIN]))
        candidate=pd.DataFrame(dict(symbol=["ONE"]*5+["TWO"],
                                    t=np.array([26,27,100,173,174,100])*MIN))
        np.testing.assert_array_equal(purge35(candidate,seen),[True,False,False,False,True,True])

    def test_mixed_threshold_and_tie(self):
        p=np.array([[.25,.5,.25],[.1,.8,.1],[.6,.3,.1],[.0,.6,.4]])
        np.testing.assert_array_equal(mix_votes(p,p,.2,.2),[0,0,-1,1])
        with self.assertRaises(ValueError):mix_votes(p,p,0,.2)

    def test_trade_missing_exit_reserves_time(self):
        frame=pd.DataFrame(dict(symbol=['A','A','A','B'],day=['2026-12-19']*4,
            t=np.array([100,101,112,101])*MIN,active=[True]*4,trade=[np.nan,.5,.002,-.001],
            decision=[1,1,1,-1],rule=[0]*4,v2_selected=[0]*4))
        row=virtual(frame).query("method=='decision' and period=='all'").iloc[0]
        self.assertEqual((row.trades,row.missing),(2,1))
        self.assertAlmostEqual(row.net_bp,3)

    def test_daily_results(self):
        f=Path(__file__).with_name("archive_scores.csv")
        if not f.exists():self.skipTest('Нет сводки в минимальном образе')
        a=pd.read_csv(f)
        self.assertEqual(len(a),42)
        for _,g in a.groupby(["target","candidate","baseline","block_last_zero"]):
            self.assertEqual(len(g),3)
            for key in ("n","actual","candidate_signals","candidate_hits"):
                self.assertEqual(g.loc[g.period=="all",key].item(),g.loc[g.period!="all",key].sum())


    def test_soxs_from_archive(self):
        # Независимая сверка по 64 архивным строкам, не подменяет исходный пакет API.
        from ms_engine import Engine,INPUT_COLUMNS,ROOT
        from ms_feed import DATA
        source=DATA/"2026-12-18/SOXS.csv"
        if not source.exists():self.skipTest("Нужен архив 18 декабря")
        stamp=1797593974122
        t=stamp//MIN*MIN-MIN
        df=pd.read_csv(source).sort_values("timestamp")
        part=df.loc[df.timestamp<=t].tail(64)
        np.testing.assert_array_equal(part.timestamp.to_numpy(),t+MIN*np.arange(-63,1))
        env=json.loads((ROOT/'examples.json').read_bytes())['input']
        item=dict(env['items'][0],symbol="SOXS",windowStartTimestamp=t-63*MIN,windowEndTimestamp=t,
                  features=part[INPUT_COLUMNS].values.tolist())
        env["items"]=[item]
        result=Engine().predict(env,item,stamp)
        self.assertEqual((result["predicted_turn_event"],result["predicted_turn_state"],result["paperSide"]),
                         ("TURN_UP","NEUTRAL",0))
        self.assertAlmostEqual(result["event_probabilities"]["TURN_UP"],.85039695,places=6)


@unittest.skipUnless((Path(__file__).parent/"artifacts/release.json").is_file(), "Local weights required")
class ScreenerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import dashboard
        cls.app=dashboard
        cls.fixture=json.loads(Path(__file__).with_name("examples.json").read_bytes())

    def test_no_window_is_retryable(self):
        d=self.app
        with patch.object(d,"snapshot",return_value=(1234,{"items":[]})),patch.object(d,"last_fetch",0), \
             patch.object(d,"stream",{}),patch.object(d,"feed_summary",{}),patch.object(d,"feed_empty",False), \
             patch.object(d,"live_updates",set()):
            reply=d.payload("live",None,"1m",None)
            self.assertEqual(reply["code"],"AWAITING_WINDOW")
            self.assertEqual(reply["feed"],{"total":0,"receivedAt":1234,"counts":{}})

    def test_stale_boundary_and_gap(self):
        d=self.app
        end=200*MIN
        signal=[1,1,1,[],[],[],None,end+MIN]
        series={j*MIN:[j*MIN,1,1,1,1,1,None] for j in range(169,201)}
        series[end][-1]=signal
        with patch.object(d,"live"),patch.object(d,"stream",{"ONE":series}), \
             patch.object(d.time,"time_ns",return_value=(end+3*MIN)*1000000) as clock:
            first=d.screener("live",0)["items"][0]
            self.assertTrue(first["fresh"])
            self.assertEqual(first["change"],0)
            self.assertIsNone(first["v2"])
            clock.return_value+=1000000
            del series[end-MIN]
            second=d.screener("live",0)["items"][0]
            self.assertFalse(second["fresh"])
            self.assertIsNone(second["change"])
            self.assertEqual(len(second["prices"]),1)

    def test_db_restart_uses_matching_snapshot(self):
        from ms_service import Runtime
        from contextlib import closing
        d=self.app
        env=self.fixture["input"]
        now=self.fixture["success"]["receivedAt"]
        with tempfile.TemporaryDirectory() as home,patch.object(d,"DATA",Path(home)),patch.object(d,"record",{}):
            with closing(Runtime(d.ROOT/"artifacts",Path(home)/"dashboard-state","decision")) as rt:
                self.assertTrue(rt.ready)
                result=rt.predict(env,env["items"][0],now)
                self.assertEqual(result["status"],"OK")
            d.read_record()
            self.assertFalse(d.record)
            (Path(home)/f"{now}.json").write_text(json.dumps(env),encoding='utf8')
            d.read_record()
            rows=d.screener("record",now)["items"]
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["action"],result["paperSide"])
            self.assertEqual(rows[0]["symbol"],result["symbol"])
            self.assertFalse(rows[0]["fresh"])
