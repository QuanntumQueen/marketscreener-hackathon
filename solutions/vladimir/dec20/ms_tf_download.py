"""Подвыборка по списку на начало обучения. Секреты и CSV не публикуются."""
from datetime import date,timedelta
from pathlib import Path
import re,time,json
from ms_feed import ARCHIVE,DATA,fetch

if __name__=='__main__':
    dest=DATA/'tf_source'
    dest.mkdir(parents=True,exist_ok=True)
    symbols=None
    for i in range(32):
        day=str(date(2026,9,14)+timedelta(days=i))
        url=ARCHIVE+day+'/'
        listing=fetch(url).decode()
        names=set(re.findall(r'href="([a-zA-Z0-9_-]+)\.csv"',listing))
        if symbols is None:
            symbols=sorted(names)[:16]
            print(symbols,flush=True)
        for symbol in symbols:
            if symbol not in names: continue
            path=dest/f'{day}_{symbol}.csv'
            if not path.exists():
                raw=fetch(url+symbol+'.csv')
                assert b'timestamp' in raw[:100]
                path.write_bytes(raw)
                time.sleep(.04)
        print(day,len(names.intersection(symbols)),flush=True)
