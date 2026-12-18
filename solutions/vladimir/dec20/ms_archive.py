import re, sys
from ms_feed import ARCHIVE, DATA, fetch

DAY = '2026-12-17'
folder = DATA/DAY

if __name__ == '__main__':
    for day in (['2026-12-'+str(i) for i in range(14,18)] if '--all' in sys.argv else [DAY]):
        dest=DATA/day
        dest.mkdir(parents=True,exist_ok=True)
        url=ARCHIVE+day+'/'
        files=re.findall(r'href="([A-Za-z0-9_-]+\.csv)"',fetch(url).decode())
        print(day,len(files),flush=True)
        for name in files:
            if not (dest/name).exists():
                (dest/name).write_bytes(fetch(url+name))
