import json,sqlite3,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from ms_service import Runtime
from ms_tf import aggregate,online,initialize,ingest,MIN,FIELDS,STEPS,HISTORY,bootstrap,ROOT

class Aggregation(unittest.TestCase):
    def setUp(self):
        self.rows=[(i*MIN,float(i),10,20,5,11,2) for i in range(320)]

    def test_calendar(self):
        for tf,width in STEPS.items():
            rows=[(i*MIN,i,10+i,20+i,5+i,11+i,2) for i in range(width)]
            frame=pd.DataFrame(rows,columns=FIELDS)
            bars=aggregate(frame,width,width*MIN)
            row=bars.iloc[0]
            self.assertTrue(row.complete)
            self.assertEqual(list(row[['open','high','low','close','volume']]),[10,19+width,5,10+width,2*width])
            self.assertEqual(list(row[['rd_open','rd_high','rd_low','rd_close']]),[0,width-1,0,width-1])
            early=aggregate(frame,width,width*MIN-1)
            self.assertFalse(early.complete.any())

    def test_gap_duplicate(self):
        frame=pd.DataFrame(self.rows[:4]+[self.rows[1]],columns=FIELDS)
        self.assertFalse(aggregate(frame,5,5*MIN).complete.any())
        db=sqlite3.connect(':memory:')
        initialize(db)
        with db:
            self.assertEqual(ingest(db,'A',self.rows[:-1],320*MIN),319)
            self.assertEqual(ingest(db,'A',self.rows[:-1],320*MIN),0)
            self.assertEqual(ingest(db,'B',self.rows[-1:],320*MIN),1)
        art=dict(models={},version='test')
        self.assertEqual(online(db,art,'A','5m',320*MIN)['status'],'WARMUP')
        with db: ingest(db,'A',self.rows[-1:],320*MIN)
        self.assertEqual(online(db,art,'A','5m',320*MIN)['status'],'INSUFFICIENT_TRAINING_DATA')
        db.close()

    def test_bootstrap(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'A.csv'
            pd.DataFrame(self.rows,columns=FIELDS).assign(symbol='A').to_csv(path,index=False)
            db=sqlite3.connect(str(path)+'.db')
            self.assertEqual(bootstrap(db,[path],319*MIN),319)
            db.close()
            db=sqlite3.connect(str(path)+'.db')
            self.assertEqual(bootstrap(db,[path],320*MIN),1)
            self.assertEqual(bootstrap(db,[path],320*MIN),0)
            db.close()

    def test_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime=Runtime(Path(temp),Path(temp),'decision')
            self.assertFalse(runtime.ready)
            runtime.close()

class Deployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=Path(os.environ.get('MS_MODELS',ROOT/'artifacts'))

    def test_restore_and_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            f=json.loads((ROOT/'examples.json').read_bytes())
            e=f['input']
            item=e['items'][0]
            now=f['success']['receivedAt']
            for status in ('OK','DUPLICATE'):
                r=Runtime(self.folder,Path(temp),'decision')
                try:
                    self.assertTrue(r.ready,r.error)
                    ans=r.predict(e,item,now)
                    self.assertEqual(ans['status'],status)
                    if status=='OK':
                        self.assertEqual(ans['decision'],'SELL')
                        self.assertEqual(ans['windowCloseTimestamp'],now)
                    self.assertEqual(r.db.execute('SELECT COUNT(*) FROM delivered').fetchone()[0],1)
                    self.assertEqual(r.db.execute('SELECT COUNT(*) FROM bars').fetchone()[0],64)
                finally: r.close()

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            (p/'release.json').write_bytes((self.folder/'release.json').read_bytes())
            (p/'dec20.joblib').write_bytes(b'invalid')
            r=Runtime(p,p,'decision')
            self.assertFalse(r.ready)
            self.assertEqual(r.error,'CHECKSUM')
            with patch.dict(os.environ,MS_RELEASE='not-released'):
                r=Runtime(self.folder,p,'decision')
                self.assertFalse(r.ready)
                self.assertEqual(r.error,'VERSION')

    def test_active_tf(self):
        with tempfile.TemporaryDirectory() as temp:
            r=Runtime(self.folder,Path(temp),'stack')
            try:
                self.assertTrue(r.ready,r.error)
                self.assertIn('5m',r.tf['models'])
                for tf in r.tf['models']:
                    width=STEPS[tf]
                    n=HISTORY[tf]*width
                    rows=[(i*MIN,i,10,20,5,11,2) for i in range(n)]
                    with r.db: ingest(r.db,tf,rows,n*MIN)
                    result=online(r.db,r.tf,tf,tf,n*MIN)
                    self.assertEqual(result['status'],'OK')
                    self.assertEqual(result['closed'],n*MIN)
                    self.assertEqual(online(r.db,r.tf,tf,tf,n*MIN)['status'],'DUPLICATE')
            finally:r.close()
