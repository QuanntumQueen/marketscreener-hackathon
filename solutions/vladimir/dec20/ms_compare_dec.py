"""Парная проверка замороженных моделей по локальным записям API.

python ms_compare_dec.py actual18.pkl actual29.pkl
Доверенные файлы joblib содержат пару (таблица, окна). В таблице нужны
symbol, t, close (метка разворота), state. Неизвестную метку обозначает 9.
Все цены, исходные окна и идентификаторы инструментов остаются локальными.
Оцениваются ответы на момент закрытия свечи без симуляции исполнения.
block_last_zero=True означает замену прогноза на нулевой класс при нулевом
объёме последней свечи. Само окно остаётся в оценке. При False работают
только общие требования к 64 свечам. Пороги весов остаются неизменными.
delta — изменение Macro F1 относительно baseline, gain_pct — прирост в %.
delta_p025 и delta_p975 — процентили парной разницы по выборкам инструментов.
Они не учитывают изменение рыночного режима при смене дня.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from ms_decision import Decision, FILE, STACK, actions, checksum, features
from ms_engine import MIN, ROOT, choice, liquid_windows
from ms_features import valid
from ms_v2 import FILE as V2_FILE, infer
from ms_v2_data import make_x


def load_frozen():
    release = json.loads((ROOT / "artifacts/release.json").read_bytes())
    plan = json.loads((ROOT / "V2-results.json").read_bytes())["plan"]
    for path, digest in [(FILE, release["files"][FILE.name]),
                         (STACK, release["files"][STACK.name]),
                         (V2_FILE, plan["sha256"])]:
        if checksum(path) != digest:
            raise ValueError(f"Контрольная сумма не совпала для {path.name}")
    model = Decision()
    candidate = joblib.load(V2_FILE)
    if candidate["selected"] != plan["selected"] or candidate["cut"] != plan["thresholds"]:
        raise ValueError("Настройки V2 не совпали с протоколом")
    return model, candidate


def predict(path, model, candidate):
    return predict_windows(*joblib.load(path), model, candidate)


def predict_windows(d, w, model, candidate, probabilities=None):
    w = np.asarray(w, dtype=float)
    if w.shape != (len(d), 64, 6) or not len(d) or not valid(w.reshape(-1, 6)).all():
        raise ValueError("Нарушена структура входных окон")
    if not liquid_windows(w).all():
        raise ValueError("Во входе есть окна с более чем 32 нулевыми объёмами")
    if not d[["close", "state"]].isin([-1, 0, 1, 9]).all().all():
        raise ValueError("Ожидались метки −1, 0, 1 или код пропуска 9")
    t = d.t.to_numpy()
    if d.symbol.isna().any() or np.any(t % MIN):
        raise ValueError("Проверьте ключи окон")
    result = d[["symbol", "t", "close", "state"]].copy()
    result["day"] = pd.to_datetime(t, unit="ms", utc=True).strftime("%Y-%m-%d")
    active = w[:, -1, 5] > 0
    result["active"] = active
    result["joint"] = np.where((d.close == 9) | (d.state == 9), 9,
                               np.where(d.close == d.state, d.close, 0))
    # Сначала берём исходные решения. Одинаковая блокировка применяется
    # в сравнении ко всем моделям после расчёта их вероятностей.
    with threadpool_limits(limits=2):
        event, state = model.scores(w, t)
        p = model.art["model"].predict_proba(features(event, state))
        raw_v2, v2 = infer(candidate, make_x(w, t), np.ones(len(d), dtype=bool))
        if probabilities is not None:
            probabilities.append(np.hstack([event,state,raw_v2["h3"],raw_v2["state"]]))
    turn = np.array([choice(x, model.event_threshold) for x in event])
    direction = np.array([choice(x, model.d["enter"]) for x in state])
    result["v1_turn"] = turn
    result["v1_state"] = direction
    result["rule"] = np.where(turn == direction, turn, 0)
    result["decision"] = actions(turn, p, model.art["threshold"])
    result["v2_turn"] = v2["h3"]
    result["v2_state"] = v2["state"]
    # Для событий сравниваем согласие и объединение с отменой при конфликте знаков.
    result["turn_agree"] = np.where(turn == v2["h3"], turn, 0)
    result["turn_union"] = np.sign(turn + v2["h3"]).astype(int)
    result["v2_selected"] = v2[candidate["selected"]]
    # Если есть сохранённые ответы, проверяем порядок строк и паритет.
    for key, raw in [("v1", turn), ("dir1", direction),
                     ("v2", np.where(active, v2["h3"], 0)),
                     ("dir2", np.where(active, v2["state"], 0))]:
        if key in d:
            np.testing.assert_array_equal(raw, d[key].to_numpy(), err_msg=key)
    return result


def macro(cm):
    """Равные веса трёх классов, отсутствующий класс получает F1=0."""
    denom = cm.sum(-1) + cm.sum(-2)
    f = 2 * np.diagonal(cm, axis1=-2, axis2=-1) / np.maximum(1, denom)
    return f.mean(-1)


def summarize(y, predictions, symbol_ids, weights):
    m = weights.shape[1]
    codes = symbol_ids * 9 + (y + 1) * 3 + predictions + 1
    matrices = np.bincount(codes, minlength=9*m).reshape(m, 9)
    scores = macro((weights @ matrices).reshape(-1, 3, 3))
    overall = macro(matrices.sum(0).reshape(3, 3))
    np.testing.assert_allclose(overall, f1_score(y, predictions, labels=[-1, 0, 1],
                                                 average="macro", zero_division=0))
    calls = predictions != 0
    return overall, scores, int(calls.sum()), int((calls & (predictions == y)).sum())


def compare(frame, reps, seed):
    rng = np.random.default_rng(seed)
    for target, pairs in [
        ("close", [("v1_turn", "v2_turn"), ("v1_turn", "turn_agree"), ("v1_turn", "turn_union")]),
        ("state", [("v1_state", "v2_state")]),
        ("joint", [("rule", "decision"), ("decision", "v2_selected"),
                   ("rule", "v2_selected")]),
    ]:
        part = frame.loc[frame[target] != 9]
        if part.empty:
            continue
        y = part[target].to_numpy(dtype=int)
        active = part.active.to_numpy()
        symbols, ids = np.unique(part.symbol.to_numpy(), return_inverse=True)
        m = len(symbols)
        # Выборка с возвращением целых инструментов, включая все минуты
        # и оба дня одного инструмента. Одни веса для обеих сторон пары.
        weights = rng.multinomial(m, np.full(m, 1 / m), size=reps)
        for gate in (False, True):
            scores = {}
            for baseline, candidate in pairs:
                for key in (baseline, candidate):
                    if key not in scores:
                        z = part[key].to_numpy(dtype=int)
                        scores[key] = summarize(y, np.where(active, z, 0) if gate else z,
                                                ids, weights)
                base, b, bc, bh = scores[baseline]
                alt, a, ac, ah = scores[candidate]
                low, high = np.quantile(a - b, [.025, .975])
                actual = int((y != 0).sum())
                yield dict(target=target, block_last_zero=gate, n=len(y), symbols=m,
                           zero_volume=int((~active).sum()), actual=actual,
                           baseline=baseline, candidate=candidate,
                           baseline_f1=base, candidate_f1=alt, delta=alt-base,
                           gain_pct=100*(alt/base - 1) if base else None,
                           delta_p025=low, delta_p975=high,
                           baseline_signals=bc, baseline_hits=bh,
                           candidate_signals=ac, candidate_hits=ah,
                           baseline_precision=bh/bc if bc else None,
                           candidate_precision=ah/ac if ac else None,
                           baseline_recall=bh/actual if actual else None,
                           candidate_recall=ah/actual if actual else None,
                           reps=reps, seed=seed)


def run(paths, reps=10000, seed=20261220):
    model, candidate = load_frozen()
    d = pd.concat([predict(path, model, candidate) for path in paths], ignore_index=True)
    if d.duplicated(["symbol", "t"]).any():
        raise ValueError("Повторные окна по одной монете и минуте")
    groups = list(d.groupby("day"))
    if len(groups) > 1:
        groups.append(("all", d))
    return pd.DataFrame([dict(period=day, **row) for day, frame in groups
                         for row in compare(frame, reps, seed)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="+", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT / "compare_dec.csv")
    args = cli.parse_args()
    report = run(args.inputs)
    report.to_csv(args.out, index=False, float_format="%.8f")
    print(report.iloc[:, :15].round(5).to_string(index=False))
