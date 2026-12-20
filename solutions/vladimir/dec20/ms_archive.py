import re, sys
from ms_feed import ARCHIVE, DATA, fetch

DAY = '2026-12-17'
folder = DATA/DAY

if __name__ == '__main__':
    days=([f'2026-12-{i}' for i in (18,19)] if '--holdout' in sys.argv
          else [f'2026-12-{i}' for i in range(14,18)] if '--all' in sys.argv else [DAY])
    for day in days:
        dest=DATA/day
        dest.mkdir(parents=True,exist_ok=True)
        url=ARCHIVE+day+'/'
        files=re.findall(r'href="([A-Za-z0-9_-]+\.csv)"',fetch(url).decode())
        print(day,len(files),flush=True)
        for name in files:
            if not (dest/name).exists():
                raw=fetch(url+name)
                if b'timestamp' not in raw[:256]:
                    raise ValueError(f'Некорректный архив {day}/{name}')
                temp=(dest/name).with_suffix('.part')
                temp.write_bytes(raw)
                temp.replace(dest/name)
