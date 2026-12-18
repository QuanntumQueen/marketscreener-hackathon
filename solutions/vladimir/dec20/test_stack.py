"""Сквозная проверка рабочего профиля с отдельным получателем."""
import json,unittest, threading
from http.server import HTTPServer
from unittest.mock import patch
import numpy as np
import requests
from ms_demo import Replay,Handler
from ms_engine import MIN,CONTRACT,INPUT_COLUMNS,EVENT,STATE
from ms_feed import DATA
from ms_stack import Stack,design
from ms_prepare import matrix

class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Stack()

    def setUp(self):
        self.m.last.clear()
        self.t=1797593880000
        self.i=dict(symbol='TEST',windowStartTimestamp=self.t-63*MIN,windowEndTimestamp=self.t,
            state='READY',pointsCollected=64,expectedPoints=64,reason=None,
            features=[[i/10,100+i,102+i,99+i,101+i,10] for i in range(64)])
        self.e=dict(contractVersion=CONTRACT,featureColumns=INPUT_COLUMNS,timeframe='1m',
                    lookbackSteps=64,items=[self.i])

    def test_roundtrip(self):
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            server.mock=self.m
            worker=threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def post():
                    r=requests.post(f'http://127.0.0.1:{server.server_port}/predict',json=self.e,timeout=20)
                    r.raise_for_status()
                    return r.json()[0]
                with patch('ms_demo.time.time_ns',return_value=(self.t+MIN)*1000000):
                    result=post()
                    self.assertEqual(post(),{'status':'DUPLICATE'})
                self.assertEqual(result['model_version'],self.m.version)
                self.assertEqual(result['windowCloseTimestamp'],self.t+MIN)
                self.assertEqual(result['output_contract'],'ms-mock-v1')
                self.assertIn(result['predicted_turn_event'],EVENT)
                self.assertIn(result['predicted_turn_state'],STATE)
                for k in ('event_probabilities','state_probabilities'):
                    self.assertAlmostEqual(sum(result[k].values()),1)
            finally:
                server.shutdown()
                worker.join()

    def test_no_signal(self):
        r=Replay(self.m)
        for key,value in [('state','WARMUP'),('timestamps',[1]),('features',[])]:
            r.accept(dict(self.e,items=[dict(self.i,**{key:value})]),self.t+MIN)
        r.accept(self.e,self.t+16*MIN)
        self.assertEqual(set(r.count),{'WARMUP','GAP','INVALID_FEATURES','STALE'})
        self.assertFalse(r.receipts or r.positions or r.model.last)

    def test_components(self):
        w=np.asarray([self.i['features']],dtype=float)
        x=matrix(w,[self.t])
        for bundle in self.m.bundles:
            self.assertEqual(design(bundle,x,w).shape,(1,60))
        m2=Stack()
        p=self.m.scores(w,[self.t])
        q=m2.scores(w,[self.t])
        np.testing.assert_allclose(p,q,atol=1e-6)

    @unittest.skipUnless((DATA/'split17.npz').exists(),'Проверка по декабрьскому архиву')
    def test_train_inference(self):
        d=dict(np.load(DATA/'split17.npz'))
        ix=[0,47,1000,2597]
        w,t=d['w'][ix],d['t'][ix]
        np.testing.assert_allclose(matrix(w,t),d['x'][ix],equal_nan=True)
        for j,b in enumerate(self.m.bundles):
            batch=b['meta'].predict_proba(design(b,d['x'][ix],w))
            for i in range(len(ix)):
                single=self.m.scores(w[i:i+1],t[i:i+1])[j]
                np.testing.assert_allclose(single[0],batch[i],atol=1e-5)

if __name__=='__main__': unittest.main()
