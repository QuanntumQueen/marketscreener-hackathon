"""Build the three GitHub Pages documents from synthetic data and aggregates only."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")


def build(dest):
    if dest.resolve() == ROOT:
        raise ValueError("Use a separate output directory")
    dest.mkdir(exist_ok=True, parents=True)
    chart = read("MarketScreener.html")
    data = json.loads(chart.split('<script id="sample" type="application/json">')[1].split('</script>')[0])
    if not all(d["symbols"] == ["DEMO"] and d["src"] == "demo" and
               not d["archive"] and not d["record"] for d in data.values()):
        raise ValueError("Synthetic chart required")
    snap = json.loads(read("demo_board.json"))
    if (snap["source"] != "demo" or snap.get("feed") or len(snap["items"]) != 1
            or any(r["symbol"] != "DEMO" for r in snap["items"] + snap["recent"])):
        raise ValueError("Synthetic screener required")
    bars = data["1m"]["bars"]
    if snap["items"][0]["closed"] != bars[-1][0]+60000:
        raise ValueError("Demo time mismatch")
    nav = '<a href="screener.html">Скринер и журнал</a> · <a href="validation.html">Проверка моделей</a>'
    chart = chart.replace('<p id="guide" hidden>', '<p id="guide" hidden>'+nav+' · ')
    chart = chart.replace('if(offlineData)return load("demo","DEMO","5m")',
                          'if(offlineData)return load("demo","DEMO",location.search==="?tf=1m"?"1m":"5m")')
    board = read("screener.html").replace('href="/"','href="index.html?tf=1m"').replace(
        'href="/validation"', 'href="validation.html"')
    start = board.index('<select id="source"')
    end = board.index('</button>', start)+len('</button>')
    board = board[:start]+'<select hidden id="source"><option value="demo">Демо</option></select><button hidden id="refresh"></button>'+board[end:]
    js = read("screener.js")
    start = js.index('   const r=await fetch(')
    end = js.index('   if(id!==token)',start)
    payload = json.dumps(snap, allow_nan=False, separators=(",",":"))
    if "<" in payload:
        raise ValueError("Unexpected markup")
    js = js[:start]+'   const d='+payload+'\n'+js[end:]
    js = js.replace("'/?src=demo&tf=1m'", "'index.html?tf=1m'")
    js = js.replace('Демо на синтетических свечах.', 'Демо на синтетических свечах. Прогнозы рассчитаны заранее. Прямой эфир доступен в локальном приложении.')
    board = board.replace('<script src="/screener.js"></script>', '<script>'+js+'</script>')
    board = board.replace('<title>', """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"><title>""")
    validation = read("Validation.html").replace('<main>', '<main><p><a href="index.html">График</a> · <a href="screener.html">Скринер и журнал</a></p>')
    for name, doc in [('index.html', chart), ('screener.html',board), ('validation.html',validation)]:
        if 'href="screener.html"' not in doc and name != "screener.html":
            raise ValueError("Missing navigation")
        (dest / name).write_text(doc, encoding="utf8", newline="\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
