"""Снимки студенческого API. Учетные данные хранятся отдельно."""
import time, json, os
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'private_live'
URL = os.getenv('MS_WINDOW_URL','')
ARCHIVE = os.getenv('MS_ARCHIVE_URL','')

def fetch(url):
    auth = os.getenv('MS_AUTH')
    if not auth: raise RuntimeError(401)
    if not url.startswith('https://') or not (url == URL or (ARCHIVE and url.startswith(ARCHIVE))):
        raise ValueError('Недопустимый адрес')
    for attempt in range(3):
        try:
            r = requests.get(url, auth=tuple(auth.split(':',1)), timeout=8, allow_redirects=False)
            if r.status_code == 200:
                return r.content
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

