"""Аудит оценок разворота и смещения на одну минуту. Обучение не требуется."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MINUTE = 60_000
SIDES = (-1, 1)


def prepare(frame, probabilities):
    """Проверяем порядок классов и идентичность решения V2 перед группировкой."""
    p = np.asarray(probabilities)
    if p.shape != (len(frame), 12) or not np.isfinite(p).all():
        raise ValueError("Неверное число оценок или нечисловое значение")
    if np.any((p < 0) | (p > 1)) or not np.allclose(p[:, 6:9].sum(axis=1), 1):
        raise ValueError("Неверная шкала V2")
    if frame.duplicated(["symbol", "t"]).any() or (frame.t % MINUTE).any():
        raise ValueError("Ключ инструмента и минуты не уникален или не выровнен")
    if not frame[["close", "v2_turn"]].isin([-1, 0, 1]).all().all():
        raise ValueError("Неизвестный класс")
    d = frame[["symbol", "t", "close", "active", "v2_turn"]].copy()
    if "v1_turn" in frame:
        d["v1_turn"] = frame["v1_turn"]
    d["score"] = np.maximum(p[:, 6], p[:, 8])
    side = np.sign(p[:, 8] - p[:, 6]) * (d.score >= 0.20900082054477445)
    if not np.array_equal(side, d.v2_turn):
        raise ValueError("Решения V2 не совпадают с оценками")
    d["event"] = np.where(d.active, side, 0).astype(int)
    return d


def boundaries(reference):
    cuts = {}
    for sign in SIDES:
        values = reference.loc[reference.event == sign, "score"]
        if values.empty:
            raise ValueError("Нет примеров для одного из направлений")
        cuts[sign] = np.r_[0., values.quantile([.25, .50, .75]).to_numpy()]
    return cuts


def score_counts(d, cuts, day):
    rows = []
    for side in SIDES:
        actual = int((d.close == side).sum())
        for q, limit in zip((0, 25, 50, 75), cuts[side], strict=True):
            use = (d.event == side) & (d.score >= limit)
            rows.append([day, side, q, limit, int(use.sum()),
                         int((use & (d.close == side)).sum()), actual])
    return rows


def timing_counts(d, day):
    """Точное совпадение приоритетно. Равные расстояния разрешаем в пользу раннего сигнала."""
    rows = []
    for side in SIDES:
        count = np.zeros(7, dtype=int)
        for _, group in d.groupby("symbol"):
            actual = set(group.loc[group.close == side, "t"])
            predictions = set(group.loc[group.event == side, "t"])
            opposite = set(group.loc[group.close == -side, "t"])
            total, alarms = len(actual), len(predictions)
            matches = []
            for shift in (0, -MINUTE, MINUTE):
                found = {t for t in actual if t + shift in predictions}
                matches.append(len(found))
                actual -= found
                predictions -= {t + shift for t in found}
            wrong_sign = len(predictions & opposite)
            count += [total, alarms, *matches, wrong_sign, len(predictions) - wrong_sign]
        rows.append([day, side, *count])
    return rows


def causes(d, day, folder):
    """Разложение по первому нарушенному условию разметки. Правое плечо только для аудита."""
    count = {}
    for symbol, g in d.groupby("symbol"):
        raw = pd.read_csv(folder / f"{symbol}.csv").sort_values("timestamp")
        if raw.timestamp.duplicated().any():
            raise ValueError("Повторные свечи")
        blocks = raw.timestamp.diff().ne(MINUTE).cumsum()
        events = {int(r.t): r for r in g.itertuples() if r.event}
        for _, bars in raw.groupby(blocks):
            if len(bars) < 74:
                continue
            c = bars.close.to_numpy(float)
            x = np.log(c)
            steps = np.diff(np.unique(c[:64]))
            tick = steps.min() / np.median(c[:64]) if len(steps) else 0
            for i, t in enumerate(bars.timestamp):
                r = events.pop(t, None)
                if r is None:
                    continue
                if i < 63 or i + 10 >= len(x):
                    raise ValueError("Разрыв в окне")
                left = r.event * (x[i-3:i] - x[i])
                right = r.event * (x[i+1:i+4] - x[i])
                volatility = .65 * np.diff(x[i-63:i+1]).std(ddof=1) * np.sqrt(3)
                limit = max(volatility, 3 * tick)
                if left.min() < 0:
                    reason = "left_extreme"
                elif left.max() < volatility:
                    reason = "left_amplitude"
                elif left.max() < limit:
                    reason = "left_tick"
                elif right.min() <= 0:
                    reason = "right_extreme"
                elif right.max() < limit:
                    reason = "right_amplitude"
                elif r.close != r.event:
                    reason = "spacing"
                else:
                    reason = "hit"
                if (reason == "hit") != (r.close == r.event):
                    raise ValueError("Нарушена эквивалентность разметки")
                key = day, int(r.event), reason
                count[key] = count.get(key, 0) + 1
        if events:
            raise ValueError("Не все сигналы найдены в архиве")
    return [[*key, count[key]] for key in sorted(count)]


def stability(d, seen):
    """Синхронно убираем целые часы рынка и проверяем зависимость от отдельных тикеров."""
    from ms_compare_dec import summarize, macro
    rows, counts = [], []
    for cohort, subset in [("all", d), ("seen17", d[d.symbol.isin(seen)]),
                           ("absent17", d[~d.symbol.isin(seen)])]:
        if not len(subset):
            continue
        y = subset.close.to_numpy(dtype=int)
        for block, keys in [("symbol", subset.symbol), ("utc_hour", subset.t // 3600000),
                            ("utc_3h", subset.t // 10800000)]:
            labels, index = np.unique(keys, return_inverse=True)
            n = len(labels)
            rng = np.random.default_rng(20261220)
            weights = rng.multinomial(n, np.full(n, 1/n), size=10000)
            pairs = []
            for name in ("v1_turn","v2_turn"):
                votes = np.where(subset.active, subset[name], 0).astype(int)
                f, samples, *_ = summarize(y, votes, index, weights)
                codes = index*9 + (y+1)*3 + votes+1
                matrices = np.bincount(codes, minlength=n*9).reshape(n, 3, 3)
                for number, mat in enumerate(matrices):
                    counts.append([cohort, block, number, name, *mat.ravel()])
                loo = macro(matrices.sum(axis=0) - matrices)
                pairs.append((f, samples, loo))
            a, b = pairs
            low, high = np.quantile(b[1]-a[1], [.025, .975])
            delta = b[2]-a[2]
            rows.append([cohort, block, len(subset), subset.symbol.nunique(), n,
                         a[0], b[0], low, high, delta.min(), delta.max()])
    report = pd.DataFrame(rows, columns="cohort block windows symbols groups v1 v2 low high omit_min omit_max".split())
    columns = ["cohort", "block", "group", "model"] + [f"n{i}{j}" for i in range(3) for j in range(3)]
    return report, pd.DataFrame(counts, columns=columns)


def collect(read_day, folder):
    scores, timing, reasons, held = [], [], [], []
    for day in (17, 18, 19):
        d = read_day(day)
        if day == 17:
            cuts = boundaries(d)
            seen = set(d.symbol)
        else:
            held.append(d)
        scores.extend(score_counts(d, cuts, day))
        timing.extend(timing_counts(d, day))
        reasons.extend(causes(d, day, folder / f"2026-12-{day}"))
    return (pd.DataFrame(scores, columns="day side q limit alarms hits actual".split()),
            pd.DataFrame(timing, columns="day side actual alarms exact early late opposite other".split()),
            pd.DataFrame(reasons, columns=["day", "side", "reason", "count"]),
            *stability(pd.concat(held, ignore_index=True), seen))


def rebuild(day):
    from ms_compare_dec import load_frozen, predict_windows
    from ms_validate import samples
    rows, _ = samples(f"2026-12-{day}")
    frame = pd.DataFrame([(s, t, a, b) for s, t, _, a, b, _ in rows],
                         columns=["symbol", "t", "close", "state"])
    models = load_frozen()
    probs, frames = [], []
    for i in range(0, len(rows), 2048):
        w = np.stack([r[2] for r in rows[i:i+2048]])
        frames.append(predict_windows(frame.iloc[i:i+2048], w, *models, probabilities=probs))
    return prepare(pd.concat(frames, ignore_index=True), np.vstack(probs))


if __name__ == "__main__":
    from ms_feed import DATA
    scores, timing, reasons, robust, matrices = collect(rebuild, DATA)
    matrices.to_csv(ROOT / "quality_blocks.csv", index=False, lineterminator="\n")
    robust.to_csv(ROOT / "quality_stability.csv", index=False, float_format="%.10f", lineterminator="\n")
    reasons.to_csv(ROOT / "quality_causes.csv", index=False, lineterminator="\n")
    scores.to_csv(ROOT / "quality_scores.csv", index=False, lineterminator="\n")
    timing.to_csv(ROOT / "quality_timing.csv", index=False, lineterminator="\n")
