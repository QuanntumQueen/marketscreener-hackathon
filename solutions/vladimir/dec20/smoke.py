"""Локальный тест API на искусственной истории. Никаких внешних отправок."""
from pathlib import Path
import json,time,requests,os,uuid
url='http://127.0.0.1:'+os.getenv('MS_HOST_PORT','8770')
def post(path,body):
    r=requests.post(url+path,json=body,timeout=30)
    r.raise_for_status()
    return r.json()

def smoke():
    assert requests.get(url+'/health',timeout=5).json()['status']=='alive'
    ready=requests.get(url+'/ready',timeout=5).json()
    assert ready['ready']
    f=json.loads(Path(__file__).with_name('examples.json').read_bytes())['input']
    symbol='FIXTURE-'+uuid.uuid4().hex[:12]
    m=60000
    t=int(time.time()*1000)//(5*m)*5*m
    # Последнее окно закрывает текущий пятиминутный интервал. Догрузка предшествующих
    # минут для теста выполняется отдельной командой bootstrap.
    item=f['items'][0]
    item.update(symbol=symbol,windowStartTimestamp=t-64*m,windowEndTimestamp=t-m)
    ans=post('/predict',f)[0]
    assert ans['status']=='OK' and ans['model_version']==ready['version']
    assert post('/predict',f)==[{'status':'DUPLICATE'}]
    assert post('/timeframe',dict(symbol=symbol,timeframe='5m'))[0]['status']=='WARMUP'
    print(json.dumps(dict(profile=ready['profile'],decision=ans.get('decision'),duplicate=True,warmup=True)))
if __name__=='__main__': smoke()
