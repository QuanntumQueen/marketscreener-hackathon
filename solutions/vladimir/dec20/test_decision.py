import json, threading, unittest
from unittest.mock import patch
from http.server import HTTPServer
import numpy as np
import requests
from ms_decision import Decision,VERSION,MIN,actions,features,ROOT
from ms_demo import Handler,Replay

class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Decision()

    def setUp(self):
        self.model.last.clear()
        fixture=json.loads((ROOT/'examples.json').read_bytes())
        self.env=fixture['input']
        self.i=self.env['items'][0]
        self.now=fixture['success']['receivedAt']

    def test_decision_gate(self):
        p=np.array([[.1,.2,.7],[.1,.2,.7],[.1,.2,.7],[.7,.2,.1]])
        self.assertEqual(actions([0,-1,1,-1],p,.5).tolist(),[0,0,1,-1])
        self.assertEqual(actions([1],p[:1],.8).tolist(),[0])
        with self.assertRaises(ValueError):
            features(p,p*2)

    def test_rejected(self):
        model=self.model
        for item,now in [(dict(self.i,state='WARMUP'),self.now),(dict(self.i,features=[]),self.now),
                         (self.i,self.now-1),(self.i,self.now+15*MIN)]:
            answer=model.predict(self.env,item,now)
            self.assertNotIn('signal',answer)
            self.assertNotIn('decision',answer)
        self.assertFalse(model.last)
        late=model.predict(self.env,self.i,self.now+2*MIN+1)
        self.assertEqual(late['skip_reason'],'LATE')
        self.assertIsNone(late['signal'])

    def test_model_failure(self):
        with patch.object(self.model.art['model'],'predict_proba',side_effect=RuntimeError()):
            self.assertEqual(self.model.predict(self.env,self.i,self.now),{'status':'DECISION_ERROR'})
        self.assertFalse(self.model.last)
        self.assertEqual(self.model.predict(self.env,self.i,self.now)['status'],'OK')

    def test_http_dry_run(self):
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            server.mock=self.model
            worker=threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def post():
                    r=requests.post(f'http://127.0.0.1:{server.server_port}/predict',json=self.env,timeout=10)
                    r.raise_for_status()
                    return r.json()[0]
                with patch('ms_demo.time.time_ns',return_value=self.now*1000000):
                    answer=post()
                    self.assertEqual(post(),{'status':'DUPLICATE'})
                self.assertEqual(answer['model_version'],VERSION)
                self.assertEqual(answer['output_contract'],'ms-decision-result-v1')
                self.assertEqual(answer['windowCloseTimestamp'],self.now)
                self.assertGreaterEqual(answer['createdAt'],answer['state_available_ms'])
                self.assertGreaterEqual(answer['createdAt'],answer['event_available_ms'])
                self.assertAlmostEqual(sum(answer['decision_probabilities'].values()),1)
                self.assertEqual(answer['signal'],{-1:'SELL',0:None,1:'BUY'}[answer['paperSide']])
            finally:
                server.shutdown()
                worker.join()

    def test_decisions_match_archive(self):
        from ms_feed import DATA
        if not (DATA/'decision-test.csv').exists(): self.skipTest('Требуется архив')
        import pandas as pd
        df=pd.read_csv(DATA/'decision-test.csv')
        d=np.load(DATA/'split17.npz')
        for side in (-1,0,1):
            index=df.index[df.decision.eq(side)][0]
            t=int(d['t'][index])
            item=dict(self.i,symbol=str(d['s'][index]),windowStartTimestamp=t-63*MIN,
                      windowEndTimestamp=t,features=d['w'][index].tolist())
            self.model.last.clear()
            prediction=self.model.predict(self.env,item,t+MIN)
            self.assertEqual(prediction['paperSide'],side)
            self.assertEqual(prediction['ruleSide'],df.rule[index])
            np.testing.assert_allclose(list(prediction['decision_probabilities'].values()),
                df.loc[index,['sell','absent','buy']].to_numpy(dtype=float),atol=1e-5)
