"""Временные границы и защита от подстановки будущих баров."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ms_capture_eval import read_day, label_day
from ms_engine import MIN, ROOT


class RecordedDay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.day = Path(tmp.name)
        raw = self.day / "raw"
        raw.mkdir()
        t = 30000*MIN
        env = json.loads((ROOT / "examples.json").read_bytes())["input"]
        item = env["items"][0]
        env["items"]=[item]
        c = 100+np.sin(np.arange(90)*.42)
        self.x = np.array([[0, v,v+.1,v-.1,v,50] for v in c])
        for i in range(63,90):
            item.update(windowStartTimestamp=t+(i-63)*MIN,windowEndTimestamp=t+i*MIN,
                        features=self.x[i-63:i+1].tolist())
            payload = dict(envelope=env,receivedAt=t+(i+1)*MIN+2000)
            (raw/f"{i:03}.json").write_text(json.dumps(payload),encoding="utf-8")

    @patch("builtins.print")
    def test_bounds(self, _):
        data = read_day(self.day)
        labels,w = label_day(data,{})
        self.assertEqual(len(labels),24)
        self.assertEqual((labels.state!=9).sum(),17)
        np.testing.assert_array_equal(w[0],self.x[:64])
        # Изменение будущего подтверждения не должно менять вход.
        data.loc[64:66,"close"] *= 1.02
        _,other = label_day(data,{})
        np.testing.assert_array_equal(w[0],other[0])

    def test_revised(self):
        path = self.day/"raw"/"064.json"
        sample = json.loads(path.read_bytes())
        sample["envelope"]["items"][0]["features"][0][0] += 1
        path.write_text(json.dumps(sample))
        with self.assertRaisesRegex(ValueError,"не совпадают"):
            read_day(self.day)
