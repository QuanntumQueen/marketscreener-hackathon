"""Воспроизведение полученных пакетов 1m на временной базе без сети и записи сделок."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
from ms_engine import ROOT, check
from ms_service import Runtime


def packets(folder):
    files = []
    for path in folder.glob("*.json"):
        capture = json.loads(path.read_bytes())
        stamp = capture["receivedAt"]
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("Неверное время получения пакета")
        files.append((stamp, path))
    if not files:
        raise ValueError("В каталоге нет снимков receivedAt + envelope")
    for stamp, path in sorted(files):
        capture = json.loads(path.read_bytes())
        if stamp != capture["receivedAt"]:
            raise ValueError("Запись изменилась во время проверки")
        env = capture["envelope"]
        if not isinstance(env.get("items"), list):
            raise ValueError("Нет списка окон")
        yield stamp, env


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def audit(folder):
    """Проверяем порядок, политику повторов и полное восстановление каждой квитанции."""
    receipts, last = {}, {}
    codes, times = Counter(), []
    replayed = 0

    def expected(env, item, stamp):
        reason = check(env, item, stamp)
        if reason:
            return reason
        previous = last.get(item["symbol"])
        end = item["windowEndTimestamp"]
        if previous is None or end > previous:
            return "OK"
        return "DUPLICATE" if previous == end else "OUT_OF_ORDER"

    with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, MS_SHADOW="1"):
        def open_runtime():
            return closing(Runtime(ROOT/"artifacts", Path(home), "decision"))

        with open_runtime() as rt:
            require(rt.ready, "Модель недоступна")
            for stamp, env in packets(folder):
                items = env["items"]
                start = time.perf_counter()
                results = rt.predict_many(env, items, stamp)
                times.append(time.perf_counter()-start)
                for item, result in zip(items, results, strict=True):
                    code = expected(env, item, stamp)
                    require(result["status"] == code, "Неожиданный статус входного окна")
                    codes[code] += 1
                    if code == "OK":
                        require(result.get("shadow", {}).get("status") == "OK", "Нет ответа V2")
                        symbol, end = item["symbol"], item["windowEndTimestamp"]
                        require((symbol, end) not in receipts, "Двойная выдача")
                        receipts[symbol, end] = result
                        last[symbol] = end
                again = rt.predict_many(env, items, stamp)
                for item, result in zip(items, again, strict=True):
                    code = expected(env, item, stamp)
                    require(result["status"] == code and code != "OK", "Ошибка повтора")
                    replayed += int(code in ("DUPLICATE", "OUT_OF_ORDER"))

        with open_runtime() as fresh:
            require(fresh.ready, "Ошибка перезапуска")
            for (symbol, end), response in receipts.items():
                require(fresh.stored_result(symbol, end) == {"status":"STORED", "result":response},
                        "Ответ после перезапуска отличается")
            count = fresh.db.execute("SELECT COUNT(*) FROM delivered").fetchone()[0]
            require(count == len(receipts), "Количество квитанций расходится")
    return dict(packets=len(times), counts=dict(codes), rejected_repeats=replayed,
                restored=len(receipts), median_ms=round(1000*float(np.median(times)), 2),
                p95_ms=round(1000*float(np.quantile(times, .95)), 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="Каталог снимков JSON с receivedAt и envelope")
    result = audit(cli.parse_args().folder)
    print(json.dumps(result, indent=2))
    if not result["restored"]:
        raise SystemExit("Нет ни одного допустимого окна для проверки восстановления")
