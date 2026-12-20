"""Снимки студенческого API. Учетные данные хранятся отдельно."""
import time, json, os
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'private_live'
URL = 'https://ms.2eng.ru/api/ml/ds/feature-windows?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true'
ARCHIVE = 'https://ms.2eng.ru/api/ml/ds/dataset-prod/'

class FeedAccessError(RuntimeError):
    """Нет действующих реквизитов доступа к источнику."""


def fetch(url):
    if url != URL and not url.startswith(ARCHIVE):
        raise ValueError('Недопустимый адрес')
    auth = os.getenv('MS_AUTH', '')
    if ':' not in auth or not all(auth.split(':', 1)):
        raise FeedAccessError("Для прямого эфира задайте MS_AUTH в окружении сервера и перезапустите панель.")
    for attempt in range(3):
        try:
            r = requests.get(url, auth=tuple(auth.split(':',1)), timeout=8, allow_redirects=False)
            if r.status_code == 200:
                return r.content
            if r.status_code in (401, 403):
                raise FeedAccessError("Источник отклонил доступ. Проверьте права и MS_AUTH.")
            if r.status_code < 500 or attempt==2:
                raise RuntimeError(r.status_code)
        except (requests.Timeout,requests.ConnectionError):
            if attempt==2: raise
        time.sleep(2**attempt)

def snapshot():
    DATA.mkdir(exist_ok=True)
    raw = fetch(URL)
    now = time.time_ns()//1000000
    body = json.loads(raw)
    path = DATA/f'{now}.json'
    path.with_suffix('.tmp').write_bytes(raw)
    path.with_suffix('.tmp').replace(path)
    return now, body

if __name__ == '__main__':
    import sys
    for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 1):
        if i: time.sleep(30)
        try:
            t, body = snapshot()
            print(t,len(body['items']),body['generatedAt'],flush=True)
        except Exception as exc:
            print(type(exc).__name__,flush=True)
            if isinstance(exc,RuntimeError) and exc.args[0]<500: break

