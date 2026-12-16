# Признаки Анны и Алексея из командного эксперимента MarketScreener, раздел 15.
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits
import numpy as np

FEATURE_VERSION = 'direction-features-v1'
WINDOW = 64
INPUT_COLUMNS = ['rd_value', 'open', 'high', 'low', 'close', 'volume']
EPS_VOL = 1e-6  # нижняя граница волатильности, чтобы не делить на ноль

FEATURE_NAMES = [
    'ret_1', 'ret_3', 'ret_5', 'ret_10', 'ret_20', 'ret_63',
    'ret_5_z', 'ret_10_z', 'ret_20_z', 'ret_63_z',
    'vol_63', 'vol_ratio_10_63',
    'slope_20_z', 'r2_20', 'slope_63_z', 'r2_63',
    'ema10_dist_z', 'ema10_30_z',
    'range_pos_20', 'range_20_z', 'range_pos_64', 'range_64_z',
    'hl_mean_10_z', 'body_last_z',
    'up_share_10', 'down_share_10', 'up_share_63', 'down_share_63', 'rsi_14',
    'zero_vol_share_64', 'zero_vol_share_10', 'flat_share_64',
    'vol_ratio_log', 'signed_vol_10', 'tick_w_log',
    'rd_last', 'rd_mean_64', 'rd_diff_1', 'rd_diff_10', 'rd_z_64', 'rd_slope_20',
    'tod_sin', 'tod_cos',
]


def _slope_r2(y):
    n = y.shape[1]
    x = np.arange(n, dtype='float64')
    x -= x.mean()
    yc = y - y.mean(axis=1, keepdims=True)
    slope = (yc * x).sum(axis=1) / (x ** 2).sum()
    ss_tot = (yc ** 2).sum(axis=1)
    ss_res = ((yc - slope[:, None] * x) ** 2).sum(axis=1)
    r2 = np.where(ss_tot > 0, 1 - ss_res / np.where(ss_tot > 0, ss_tot, 1), 0.0)
    return slope, r2


def _ema_last(y, span):
    a = 2.0 / (span + 1)
    e = y[:, 0].copy()
    for i in range(1, y.shape[1]):
        e = a * y[:, i] + (1 - a) * e
    return e


def anna15(windows, last_bar_ts_ms):
    """windows: массив [N, 64, 6] или [64, 6]; last_bar_ts_ms: время начала последнего бара (мс UTC).
    Возвращает float32 [N, len(FEATURE_NAMES)]."""
    w = np.asarray(windows, dtype='float64')
    if w.ndim == 2:
        w = w[None]
    if w.shape[1:] != (WINDOW, len(INPUT_COLUMNS)):
        raise ValueError(f'ожидается окно [{WINDOW}][{len(INPUT_COLUMNS)}], получено {w.shape[1:]}')
    rd, o, h, l, c, v = (w[:, :, j] for j in range(6))
    lc, lh, ll, lo = np.log(c), np.log(h), np.log(l), np.log(o)
    r = np.diff(lc, axis=1)                      # 63 минутные лог-доходности
    vol63 = r.std(axis=1, ddof=1)
    den = np.maximum(vol63, EPS_VOL)
    f = {}

    for n in [1, 3, 5, 10, 20, 63]:
        f[f'ret_{n}'] = lc[:, -1] - lc[:, -1 - n]
    for n in [5, 10, 20, 63]:
        f[f'ret_{n}_z'] = f[f'ret_{n}'] / (den * np.sqrt(n))
    f['vol_63'] = vol63
    f['vol_ratio_10_63'] = r[:, -10:].std(axis=1, ddof=1) / den

    s20, f['r2_20'] = _slope_r2(lc[:, -20:])
    s63, f['r2_63'] = _slope_r2(lc)
    f['slope_20_z'], f['slope_63_z'] = s20 / den, s63 / den

    e10, e30 = _ema_last(lc, 10), _ema_last(lc, 30)
    f['ema10_dist_z'] = (lc[:, -1] - e10) / den
    f['ema10_30_z'] = (e10 - e30) / den

    for n in [20, 64]:
        hi, lw = lh[:, -n:].max(axis=1), ll[:, -n:].min(axis=1)
        rng = hi - lw
        f[f'range_pos_{n}'] = np.where(rng > 0, (lc[:, -1] - lw) / np.where(rng > 0, rng, 1), 0.5)
        f[f'range_{n}_z'] = rng / den
    f['hl_mean_10_z'] = (lh[:, -10:] - ll[:, -10:]).mean(axis=1) / den
    f['body_last_z'] = (lc[:, -1] - lo[:, -1]) / den

    f['up_share_10'] = (r[:, -10:] > 0).mean(axis=1)
    f['down_share_10'] = (r[:, -10:] < 0).mean(axis=1)
    f['up_share_63'] = (r > 0).mean(axis=1)
    f['down_share_63'] = (r < 0).mean(axis=1)
    gain = np.clip(r[:, -14:], 0, None).sum(axis=1)
    loss = np.clip(-r[:, -14:], 0, None).sum(axis=1)
    f['rsi_14'] = np.where(gain + loss > 0, gain / np.where(gain + loss > 0, gain + loss, 1), 0.5)

    f['zero_vol_share_64'] = (v == 0).mean(axis=1)
    f['zero_vol_share_10'] = (v[:, -10:] == 0).mean(axis=1)
    f['flat_share_64'] = (h == l).mean(axis=1)
    m10, m64 = v[:, -10:].mean(axis=1), v.mean(axis=1)
    f['vol_ratio_log'] = np.log(np.where(m64 > 0, m10 / np.where(m64 > 0, m64, 1), 1.0) + 1e-6)
    tv = v[:, -10:].sum(axis=1)
    sv = (v[:, -10:] * np.sign(r[:, -10:])).sum(axis=1)
    f['signed_vol_10'] = np.where(tv > 0, sv / np.where(tv > 0, tv, 1), 0.0)
    dc = np.abs(np.diff(c, axis=1))
    mn = np.where(dc > 0, dc, np.inf).min(axis=1)
    f['tick_w_log'] = np.where(np.isfinite(mn), np.log(np.where(np.isfinite(mn), mn, 1) / c[:, -1]), np.nan)

    a = np.arcsinh(rd)                            # сжатие выбросов rd_value
    am = a.mean(axis=1)
    sd = a.std(axis=1, ddof=1)
    f['rd_last'], f['rd_mean_64'] = a[:, -1], am
    f['rd_diff_1'], f['rd_diff_10'] = a[:, -1] - a[:, -2], a[:, -1] - a[:, -11]
    f['rd_z_64'] = np.clip(np.where(sd > 0, (a[:, -1] - am) / np.where(sd > 0, sd, 1), 0.0), -10, 10)
    f['rd_slope_20'], _ = _slope_r2(a[:, -20:])

    ts = np.asarray(last_bar_ts_ms, dtype='int64').reshape(-1)
    if len(ts) != w.shape[0]:
        raise ValueError('число timestamps не совпадает с числом окон')
    mins = ((ts // 60_000) % 1440).astype('float64')
    f['tod_sin'] = np.sin(2 * np.pi * mins / 1440)
    f['tod_cos'] = np.cos(2 * np.pi * mins / 1440)

    assert set(f) == set(FEATURE_NAMES)
    return np.column_stack([f[k] for k in FEATURE_NAMES]).astype('float32')



from numpy.lib.stride_tricks import sliding_window_view
N = 64
def valid(x):
    rd, o, h, l, c, v = x.T
    return (np.isfinite(x).all(axis=1) & (l > 0) & (l <= np.minimum(o, c))
            & (h >= np.maximum(o, c)) & (v >= 0))
NAMES = ["ret1", "ret5", "ret10", "ret30", "ret63", "abs_ret1", "body", "range",
         "position", "log_volume", "volume_change", "rd", "rd_delta1", "rd_delta10",
         "rd_mean", "rd_std", "rd_delta2", "rd_delta5", "rd_accel", "rd_vol",
         "rd_prev_move", "rd_short_gap", "ret2", "prev_ret", "ret3"]
NAMES += [f"{name}_{k}" for k in (5, 15, 63)
          for name in ("price_mean_gap", "volatility", "abs_move", "range_mean",
                       "price_location", "volume_ratio", "flat_fraction")]


def alex15(x):
    """x has shape [bars,6]. Returns features for every complete rolling window."""
    x = np.asarray(x, dtype="float64")
    if x.ndim != 2 or x.shape[1] != 6 or len(x) < N or not valid(x).all():
        raise ValueError("invalid history")
    rd, o, h, l, c, v = np.ascontiguousarray(x.T)
    end = slice(N-1, None)
    last = c[end]
    def lag(a, k):
        return a[N-1-k:-k]
    def roll(a, k):
        return sliding_window_view(a, k)[-len(last):]
    def pos(lo, hi):
        return np.divide(last-lo, hi-lo, out=np.full_like(last, .5), where=hi>lo)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        r = c[1:]/c[:-1]-1
        span = (h-l)/c
        lv = np.log1p(v)
        z = [last/lag(c, k)-1 for k in (1, 5, 10, 30, 63)]
        z += [abs(z[0]), last/o[end]-1, span[end], pos(l[end], h[end]), lv[end],
              lv[end]-lag(lv, 1), rd[end], rd[end]-lag(rd, 1), rd[end]-lag(rd, 10),
              roll(rd, N).mean(1), roll(rd, N).std(1),
              rd[end]-lag(rd, 2), rd[end]-lag(rd, 5), rd[end]-2*lag(rd,1)+lag(rd,2),
              roll(np.diff(rd), 15).std(1), lag(rd,1)-lag(rd,2),
              rd[end]-roll(rd, 5).mean(1), last/lag(c,2)-1, lag(c,1)/lag(c,2)-1,
              last/lag(c,3)-1]
        for k in (5, 15, 63):
            ret = roll(r, k)
            z.extend([last/roll(c, k).mean(1)-1, ret.std(1), abs(ret).mean(1),
                      roll(span, k).mean(1), pos(roll(l, k).min(1), roll(h, k).max(1)),
                      lv[end]-np.log1p(roll(v, k).mean(1)), (ret==0).mean(1)])
        features = np.column_stack(z).astype("float32")
        if not np.isfinite(features).all():
            raise ValueError("nonfinite features")
        return features


def build_features(bars):
    close = bars.close
    spread = (bars.high - bars.low) / close
    volume = np.log1p(bars.volume)
    data = {"body": close / bars.open - 1, "range": spread}
    for size in (5, 15, 30, 63):
        data[f"return_{size}"] = close / close.shift(size) - 1
        data[f"range_{size}"] = spread.rolling(size).mean()
        data[f"volume_{size}"] = volume - volume.rolling(size).mean()
    features = pd.DataFrame(data)
    return features


def vector(window, timestamp):
    """Матрица 64 × 6, время открытия последнего бара в миллисекундах UTC."""
    a = np.asarray(window, dtype=float)
    if a.shape != (64, 6) or not valid(a).all() or type(timestamp) is not int or timestamp % 60000:
        raise ValueError("Нужны 64 корректные минутные свечи и целая метка времени в мс")
    b = alex15(a)
    h = anna15(a, [timestamp])
    base = build_features(pd.DataFrame(a, columns=INPUT_COLUMNS))
    rd = a[:, 0]
    own = np.column_stack([base[sorted(base)].to_numpy()[-1:], b[:,11:22], h[:,35:41],
                           h[:,[17,16]], rd[-1]-rd[-16], rd[-1]-rd[-64]])
    return np.column_stack([own,h,b]).astype("float32")


class Predictor:
    def __init__(self, size=97):
        if size not in (35,97):
            raise ValueError(size)
        self.artifact = joblib.load(Path(__file__).parent / "artifacts" / f"direction-{size}.joblib")
        self.last = {}

    def predict(self, symbol, timestamp, window):
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("Нет символа")
        artifact = self.artifact
        x = vector(window, timestamp)
        last, prev = self.last.get(symbol, (None, 0))
        if last is not None and timestamp <= last:
            raise ValueError("Повторная или устаревшая минута")
        if last is None or timestamp - last != 60000:
            prev = 0
        if sum(row[5] == 0 for row in window) > 32:
            self.last[symbol] = timestamp, 0
            return {"status": "LOW_LIQUIDITY"}
        with threadpool_limits(limits=1, user_api="openmp"):
            p = artifact["model"].predict_proba(x[:, artifact["indices"]])[0]
        down, _, up = p
        if prev == 1 and up >= artifact["hold"] and up >= down:
            direction = 1
        elif prev == -1 and down >= artifact["hold"] and down >= up:
            direction = -1
        elif up >= artifact["enter"] and up > down:
            direction = 1
        elif down >= artifact["enter"] and down > up:
            direction = -1
        else:
            direction = 0
        self.last[symbol] = timestamp, direction
        return dict(status="OK", version=artifact["version"], symbol=symbol, timestamp=timestamp,
                    direction=direction, probabilities=p.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Прогноз по одной или нескольким строкам JSON")
    parser.add_argument("--size", type=int, choices=[35,97], default=97)
    engine = Predictor(parser.parse_args().size)
    for line in sys.stdin:
        item = json.loads(line)
        print(json.dumps(engine.predict(item["symbol"],item["windowEndTimestamp"],item["features"])),
              flush=True)
