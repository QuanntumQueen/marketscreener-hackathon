"""Воспроизводимость диагностики и журнала без доступа к API."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from ms_quality import MINUTE as M, prepare, timing_counts, boundaries, score_counts, ROOT


def candle(i, price=100, signal=0, volume=1):
    t = i*M
    answer = [signal, 0, 0, [], [], [], None, t+M+50] if signal else None
    return [t, price, price, price, price, volume, answer]


@unittest.skipUnless((Path(__file__).parent/"artifacts/release.json").is_file(), "Local weights required")
class JournalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import dashboard
        cls.app = dashboard

    def test_strictly_three_closed(self):
        rows = {0: candle(0, signal=1), M: candle(1, 101), 2*M: candle(2, 100),
                3*M: candle(3, 104), 4*M: candle(4, 10)}
        short = self.app.recent_events({"A": rows}, 3*M)[0]
        self.assertEqual(len(short["changes"]), 2)
        self.assertEqual(short["status"], "pending")
        result = self.app.recent_events({"A": rows}, 5*M)[0]
        np.testing.assert_allclose(result["changes"], [1, 0, 4])
        self.assertEqual(result["status"], "complete")
        self.assertFalse(all(v > 0 for v in result["changes"]))

    def test_gap_timeout_zero_and_expiry(self):
        series = {0: candle(0, signal=-1), 2*M: candle(2, 99)}
        result = self.app.recent_events({"A": series}, 3*M)[0]
        self.assertEqual(result["status"], "gap")
        self.assertEqual(result["changes"], [])
        self.assertFalse(self.app.recent_events({"A": series}, 31*M))
        del series[2*M]
        self.assertEqual(self.app.recent_events({"A": series}, 6*M)[0]["status"], "gap")
        series[0][5] = 0
        self.assertFalse(self.app.recent_events({"A": series}))

    def test_shadow_modes(self):
        d = self.app
        row = candle(0, signal=1)
        row[6][0] = 0
        row[6].append(dict(status="OK", predicted_turn_event=d.EVENT[0],
                           unionEvent=d.EVENT[0], consensusEvent=d.EVENT[1]))
        r = d.recent_events({"A": {0: row}})[0]
        self.assertEqual([r[k] for k in ("v2", "turn", "union", "agree")], [-1, 0, -1, 0])
        row[6][8]["status"] = "UNAVAILABLE"
        self.assertFalse(d.recent_events({"A": {0: row}}))

    def test_restart_no_future_or_old_signal(self):
        d = self.app
        rows = {i*M: candle(i, signal=1) for i in [0, 3, 29, 30, 31]}
        with patch.object(d, "stream", {}), patch.object(d, "record", {"A": rows}):
            d.restore_stream(31*M)
            d.restore_stream(31*M)
            self.assertEqual([r["closed"] for r in d.recent_events(d.stream, 31*M)], [30*M, 4*M])
            self.assertIsNone(d.stream["A"][0][6])
            self.assertIsNotNone(rows[0][6])
            self.assertNotIn(30*M, d.stream["A"])


@unittest.skipUnless((Path(__file__).parent/"artifacts/release.json").is_file(), "Local weights required")
class RawReplayTests(unittest.TestCase):
    def test_duplicates_restart_and_order(self):
        import json
        import tempfile
        from pathlib import Path
        from ms_replay_raw import audit, packets
        fixture = json.loads((ROOT / "examples.json").read_bytes())
        stamp = fixture["success"]["receivedAt"]
        env = fixture["input"]
        env["items"] = [env["items"][0], env["items"][0]]
        with tempfile.TemporaryDirectory() as home:
            folder = Path(home)
            with self.assertRaises(ValueError):
                list(packets(folder))
            for filename, delta in [("b.json", 0), ("a.json", 1)]:
                (folder/filename).write_text(json.dumps(dict(receivedAt=stamp+delta, envelope=env)), "utf8")
            self.assertEqual([t for t, _ in packets(folder)], [stamp, stamp+1])
            report = audit(folder)
            self.assertEqual(report["counts"], {"OK":1, "DUPLICATE":3})
            self.assertEqual(report["restored"], 1)
            self.assertEqual(report["rejected_repeats"], 4)
            self.assertEqual(len(list(folder.iterdir())), 2)


class QualityTests(unittest.TestCase):
    def test_priority_and_matching(self):
        frame = pd.DataFrame(dict(symbol=list("AAAAABB"), t=np.array([0,1,2,4,5,0,1])*M,
                                  close=[0,1,0,0,1,1,0], event=[1,1,1,1,0,0,1]))
        row = timing_counts(frame, 19)[1]
        self.assertEqual(row, [19, 1, 3, 5, 1, 1, 1, 0, 2])

    def test_invalid_and_inactive(self):
        frame = pd.DataFrame(dict(symbol=["A","A"], t=[0,M], close=[-1,1],
                                  active=[True,False], v2_turn=[-1,1]))
        p = np.zeros((2,12))
        p[:,6:9] = [[.3,.6,.1],[.1,.6,.3]]
        d = prepare(frame, p)
        self.assertEqual(d.event.tolist(), [-1,0])
        with self.assertRaises(ValueError):
            boundaries(d)
        with self.assertRaises(ValueError):
            prepare(frame, p[::-1])
        frame["active"] = True
        d = prepare(frame, p)
        self.assertEqual(score_counts(d, boundaries(d), 17)[-1][-3:], [1,1,1])

    def test_stability_partitions(self):
        robust = pd.read_csv(ROOT / "quality_stability.csv")
        self.assertEqual(len(robust), 9)
        blocks = pd.read_csv(ROOT / "quality_blocks.csv")
        keys = ["cohort", "block", "group", "model"]
        self.assertFalse(blocks.duplicated(keys).any())
        for row in robust.itertuples():
            selected = blocks[(blocks.cohort==row.cohort)&(blocks.block==row.block)]
            self.assertEqual(len(selected), 2*row.groups)
            totals = selected.groupby("model").sum(numeric_only=True).drop(columns="group")
            self.assertTrue((totals.sum(axis=1)==row.windows).all())
        for _, group in robust.groupby("block"):
            parts = group.set_index("cohort")
            for key in ["symbols", "windows"]:
                self.assertEqual(parts.loc["all", key],
                                 parts.loc["seen17", key]+parts.loc["absent17", key])
            self.assertTrue((group.low <= group.high).all())
            self.assertTrue((group.omit_min <= group.omit_max).all())
            self.assertGreater(group.omit_min.min(), 0)

    def test_offline_page_from_aggregates(self):
        from build_validation import render
        page = render(pd.read_csv(ROOT / "compare_dec.csv"))
        self.assertEqual(page, (ROOT / "Validation.html").read_text("utf8"))
        self.assertEqual(page.count('class="slice '), 9)
        self.assertNotIn("private_live", page)
        self.assertNotIn("<script", page)

    def test_summary_reconciles(self):
        scores = pd.read_csv(ROOT / "quality_scores.csv")
        timing = pd.read_csv(ROOT / "quality_timing.csv")
        causes = pd.read_csv(ROOT / "quality_causes.csv")
        self.assertEqual(len(scores), 24)
        self.assertEqual(len(timing), 6)
        for r in timing.itertuples():
            self.assertEqual(r.alarms, r.exact+r.early+r.late+r.opposite+r.other)
            group = causes[(causes.day==r.day)&(causes.side==r.side)]
            self.assertEqual(r.alarms, group["count"].sum())
            self.assertEqual(r.exact, group.loc[group.reason=="hit","count"].sum())
            s = scores[(scores.day==r.day)&(scores.side==r.side)].sort_values("q")
            self.assertEqual(s.q.tolist(), [0,25,50,75])
            self.assertTrue(s.alarms.is_monotonic_decreasing)
            self.assertEqual((r.alarms,r.exact,r.actual), tuple(s.iloc[0][["alarms","hits","actual"]]))
        hold = timing[timing.day>17]
        self.assertEqual((hold.alarms.sum(),hold.exact.sum(),hold.actual.sum()), (2798,707,1806))
