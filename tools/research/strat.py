import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from lib import ema, atr, rsi, adx, sma, wilder, roll_max_prev, roll_min_prev

_ind = {}


def ind(d):
    key = (d["sym"], d["tf"])
    if key not in _ind:
        _ind[key] = dict(atr=atr(d), ema200=ema(d["c"], 200), ema50=ema(d["c"], 50), ema20=ema(d["c"], 20),
                         adx=adx(d)[0], rsi14=rsi(d["c"], 14), rsi3=rsi(d["c"], 3))
    return _ind[key]


def baseline(d, thr=0.7, sl_mult=1.5, rr=1.5, min_sl_pts=80):
    """Vectorised copy of bot/strategy.py (score model) with the bot's entry / stop / target settings."""
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]
    n = len(c)
    e9, e21 = ema(c, 9), ema(c, 21)
    r = rsi(c)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    k = np.full(n, np.nan)
    hi = swv(h, 14).max(axis=1)
    lo = swv(l, 14).min(axis=1)
    span = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        k[13:] = np.where(span > 0, (c[13:] - lo) / span * 100, 50.0)
    dd = sma(np.nan_to_num(k, nan=50.0), 3)
    a_, pdi, mdi = adx(d)
    at = atr(d)
    gap = e9 - e21
    sg = np.sign(gap)
    crossed = np.zeros(n, bool)
    for i in range(4, n):
        crossed[i] = np.any(sg[i - 3:i] != sg[i])
    trend = np.where(gap > 0, 1.0, -1.0) * (0.7 + 0.3 * crossed)
    price = np.where(c > e9, 1.0, -1.0)
    macd_s = np.where(hist > 0, 1.0, -1.0) * np.where(np.abs(hist) < np.abs(np.roll(hist, 1)), 0.5, 1.0)
    rs = np.clip((r - 50) / 15, -1, 1)
    rs = np.where(r > 75, rs * np.maximum(0, 1 - (r - 75) / 15), rs)
    rs = np.where(r < 25, rs * np.maximum(0, 1 - (25 - r) / 15), rs)
    st = np.where((k > dd) & (k < 80), 1.0, np.where((k < dd) & (k > 20), -1.0, 0.0))
    ad = np.where(np.nan_to_num(a_) > 20, np.where(pdi > mdi, 1.0, -1.0) * np.clip((np.nan_to_num(a_) - 15) / 20, -1, 1), 0.0)
    cand = (np.sign(np.roll(c - o, 1)) + np.sign(c - o)) / 2
    score = 0.20 * trend + 0.10 * price + 0.20 * macd_s + 0.15 * rs + 0.10 * st + 0.15 * ad + 0.10 * cand
    entry = np.where(np.abs(score) >= thr, np.sign(score), 0).astype(int)
    stop = np.maximum(at * sl_mult, min_sl_pts * d["point"])
    return dict(entry=entry, stop_dist=stop, tp_mult=rr, reverse=True)


def donchian(d, n_in=55, n_out=20, stop_mult=2.0, trend_filter=True, adx_min=0, trail=None, atr_rank=0.0):
    """Breakout trend-following: enter on a close beyond the prior n_in-bar channel (with the EMA200 trend),
    exit on a close beyond the n_out channel on the other side, with a hard ATR stop."""
    c = d["c"]
    I = ind(d)
    hh = roll_max_prev(d["h"], n_in)
    ll = roll_min_prev(d["l"], n_in)
    long_ = c > hh
    short_ = c < ll
    if trend_filter:
        long_ &= c > I["ema200"]
        short_ &= c < I["ema200"]
    if adx_min:
        ok = np.nan_to_num(I["adx"]) >= adx_min
        long_ &= ok
        short_ &= ok
    if atr_rank:
        a = I["atr"]
        med = np.array([np.nan] * len(a))
        med[100:] = swv(np.nan_to_num(a), 100).mean(axis=1)[:-1]
        ok = np.nan_to_num(a / med) >= atr_rank
        long_ &= ok
        short_ &= ok
    entry = np.where(long_, 1, np.where(short_, -1, 0)).astype(int)
    xl = c < roll_min_prev(d["l"], n_out)
    xs = c > roll_max_prev(d["h"], n_out)
    out = dict(entry=entry, stop_dist=I["atr"] * stop_mult, exit_long=np.nan_to_num(xl).astype(bool),
               exit_short=np.nan_to_num(xs).astype(bool))
    if trail:
        out.update(trail_mult=trail, trail_atr=I["atr"], exit_long=None, exit_short=None)
    return out


def random_entry(d, seed=0, p=0.02, n_out=10, stop_mult=2.0):
    """Control: random direction entries (same exits/stops as donchian). Should lose about the spread."""
    rng = np.random.default_rng(seed)
    I = ind(d)
    n = len(d["c"])
    entry = np.where(rng.random(n) < p, rng.choice([-1, 1], n), 0).astype(int)
    xl = d["c"] < roll_min_prev(d["l"], n_out)
    xs = d["c"] > roll_max_prev(d["h"], n_out)
    return dict(entry=entry, stop_dist=I["atr"] * stop_mult, exit_long=np.nan_to_num(xl).astype(bool),
                exit_short=np.nan_to_num(xs).astype(bool))


def pullback(d, rsi_th=25, stop_mult=2.0, max_bars=12, rsi_exit=60):
    """Connors-style RSI(3) pullback in the direction of the EMA200 / EMA50 trend."""
    c = d["c"]
    I = ind(d)
    up = (c > I["ema200"]) & (I["ema50"] > I["ema200"])
    dn = (c < I["ema200"]) & (I["ema50"] < I["ema200"])
    r3 = I["rsi3"]
    entry = np.where(up & (r3 < rsi_th), 1, np.where(dn & (r3 > 100 - rsi_th), -1, 0)).astype(int)
    return dict(entry=entry, stop_dist=I["atr"] * stop_mult, exit_long=r3 > rsi_exit, exit_short=r3 < 100 - rsi_exit,
                max_bars=max_bars)


def bollinger_rev(d, k=2.0, adx_max=22, stop_mult=2.5, max_bars=24):
    """Fade closes outside the Bollinger band when ADX says the market is ranging; exit at the mid band."""
    c = d["c"]
    I = ind(d)
    m = sma(c, 20)
    sd = np.full(len(c), np.nan)
    sd[19:] = swv(c, 20).std(axis=1)
    up, lo = m + k * sd, m - k * sd
    rng = np.nan_to_num(I["adx"], nan=99) < adx_max
    entry = np.where(rng & (c < lo), 1, np.where(rng & (c > up), -1, 0)).astype(int)
    return dict(entry=entry, stop_dist=I["atr"] * stop_mult, exit_long=np.nan_to_num(c > m).astype(bool),
                exit_short=np.nan_to_num(c < m).astype(bool), max_bars=max_bars)


def london_break(d, asia=(0, 7), window=(7, 11), stop_mult_cap=3.0, rr=2.0):
    """M15 only. Range of the Asian session (server hours), first close beyond it during the London window,
    stop at the other side of the range (capped at stop_mult_cap ATR), fixed target, one trade per day."""
    t, c, h, l = d["t"], d["c"], d["h"], d["l"]
    I = ind(d)
    hour = (t // 3600) % 24
    day = t // 86400
    n = len(c)
    entry = np.zeros(n, int)
    stop = np.full(n, np.nan)
    cur = None
    rh = rl = None
    done = False
    for i in range(n):
        if cur != day[i]:
            cur, rh, rl, done = day[i], -np.inf, np.inf, False
        if asia[0] <= hour[i] < asia[1]:
            rh, rl = max(rh, h[i]), min(rl, l[i])
        elif window[0] <= hour[i] < window[1] and not done and np.isfinite(rh) and np.isfinite(I["atr"][i]):
            a = I["atr"][i]
            if c[i] > rh:
                entry[i], stop[i], done = 1, min(c[i] - rl, stop_mult_cap * a), True
            elif c[i] < rl:
                entry[i], stop[i], done = -1, min(rh - c[i], stop_mult_cap * a), True
    stop = np.maximum(stop, 0.5 * I["atr"])
    return dict(entry=entry, stop_dist=stop, tp_mult=rr, max_bars=44)
