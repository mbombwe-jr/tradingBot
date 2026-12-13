import json, os, numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from lib import ema, atr, rsi, adx, sma, roll_max_prev, roll_min_prev, simulate, stats

DATA = os.environ.get("RESEARCH_DATA", "data")
_c = {}; _i = {}

def load_scalp(sym, tf):
    k = (sym, tf)
    if k in _c: return _c[k]
    d = json.load(open(os.path.join(DATA, f"{sym}_scalp.json"))); b = d["tf"][tf]
    t = np.array(b["time"], dtype=np.int64)
    o, h, l, c = (np.array(b[x], dtype=float) for x in ("open", "high", "low", "close"))
    sp = np.array(b["spread"], dtype=float); nz = sp[sp > 0]
    recent = np.median(nz[-3000:]) if len(nz) else 0.0
    sp = np.where(sp > 0, sp, recent) * d["point"]
    out = dict(sym=sym, tf=tf, t=t, o=o, h=h, l=l, c=c, sp=sp, point=d["point"], tick_size=d["tick_size"],
               tick_value=d["tick_value"], vmin=d["vmin"], vstep=d["vstep"], vol=np.array(b["tick_volume"], float))
    _c[k] = out; return out

def I(d):
    k = (d["sym"], d["tf"])
    if k not in _i:
        _i[k] = dict(atr=atr(d), adx=adx(d)[0], rsi2=rsi(d["c"], 2), ema={})
    return _i[k]

def E(d, n):
    x = I(d)["ema"]
    if n not in x: x[n] = ema(d["c"], n)
    return x[n]

def sess(d, h0, h1):
    hr = (d["t"] // 3600) % 24
    return (hr >= h0) & (hr < h1)

def _entry(buy, sell):
    return np.where(buy, 1, np.where(sell, -1, 0)).astype(int)

def pullback(d, fast=20, slow=50, adx_min=20, sl_atr=1.0, tp_r=1.0, h0=7, h1=17, max_bars=24, htf=0):
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]; ef, es = E(d, fast), E(d, slow); a = I(d)["atr"]
    ok = (np.nan_to_num(I(d)["adx"]) >= adx_min) & sess(d, h0, h1)
    up = (ef > es) & (ef > np.roll(ef, 3)); dn = (ef < es) & (ef < np.roll(ef, 3))
    buy = up & (l <= ef) & (c > ef) & (c > o) & ok
    sell = dn & (h >= ef) & (c < ef) & (c < o) & ok
    if htf:
        slow_t = E(d, htf); buy &= c > slow_t; sell &= c < slow_t
    return dict(entry=_entry(buy, sell), stop_dist=a * sl_atr, tp_mult=tp_r, max_bars=max_bars)

def reversion(d, n=20, z=2.0, sl_atr=1.5, adx_max=25, h0=7, h1=17, max_bars=15, use_rsi2=False):
    c = d["c"]; m = sma(c, n); sd = np.full(len(c), np.nan); sd[n - 1:] = swv(c, n).std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"): zz = (c - m) / sd
    ok = (np.nan_to_num(I(d)["adx"], nan=99) < adx_max) & sess(d, h0, h1)
    buy = (zz < -z) & ok; sell = (zz > z) & ok
    if use_rsi2:
        r2 = I(d)["rsi2"]; buy &= r2 < 10; sell &= r2 > 90
    return dict(entry=_entry(buy, sell), stop_dist=I(d)["atr"] * sl_atr, exit_long=np.nan_to_num(c >= m).astype(bool),
                exit_short=np.nan_to_num(c <= m).astype(bool), max_bars=max_bars)

def breakout(d, n=20, k=1.0, sl_atr=1.0, tp_r=1.0, h0=7, h1=17, max_bars=12, htf=0):
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]; a = I(d)["atr"]
    ok = sess(d, h0, h1) & ((h - l) >= k * a)
    buy = (c > roll_max_prev(h, n)) & (c > o) & ok
    sell = (c < roll_min_prev(l, n)) & (c < o) & ok
    if htf:
        slow_t = E(d, htf); buy &= c > slow_t; sell &= c < slow_t
    return dict(entry=_entry(buy, sell), stop_dist=a * sl_atr, tp_mult=tp_r, max_bars=max_bars)

def burst(d, k=2.0, mode="fade", sl_atr=1.0, tp_r=1.0, h0=7, h1=17, max_bars=10):
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]; a = I(d)["atr"]; rng = h - l
    big = (rng >= k * a) & sess(d, h0, h1)
    top = c >= l + 0.75 * rng; bot = c <= l + 0.25 * rng
    s = 1 if mode == "follow" else -1
    buy = big & (top if s == 1 else bot); sell = big & (bot if s == 1 else top)
    return dict(entry=_entry(buy, sell), stop_dist=a * sl_atr, tp_mult=tp_r, max_bars=max_bars)

def orb(d, opens=(7, 13), mins=30, tp_r=1.0, cap_atr=2.0, max_bars=36):
    t, h, l, c = d["t"], d["h"], d["l"], d["c"]; a = I(d)["atr"]; n = len(c)
    bar_s = int(np.median(np.diff(t))); nb = mins * 60 // bar_s
    entry = np.zeros(n, int); stop = np.full(n, np.nan)
    day = t // 86400; hr = (t // 3600) % 24; mn = (t // 60) % 60
    state = {}
    for i in range(n):
        key = (day[i], )
        for oh in opens:
            if hr[i] == oh and mn[i] == 0:
                state[oh] = dict(start=i, hi=-np.inf, lo=np.inf, done=False)
            st = state.get(oh)
            if st and not st["done"] and i - st["start"] < nb + 36:
                if i - st["start"] < nb:
                    st["hi"] = max(st["hi"], h[i]); st["lo"] = min(st["lo"], l[i])
                elif np.isfinite(a[i]):
                    if c[i] > st["hi"]:
                        entry[i] = 1; stop[i] = min(c[i] - st["lo"], cap_atr * a[i]); st["done"] = True
                    elif c[i] < st["lo"]:
                        entry[i] = -1; stop[i] = min(st["hi"] - c[i], cap_atr * a[i]); st["done"] = True
    stop = np.maximum(stop, 0.5 * a)
    return dict(entry=entry, stop_dist=stop, tp_mult=tp_r, max_bars=max_bars)

def random_scalp(d, seed=0, p=0.01, sl_atr=1.0, tp_r=1.0, h0=7, h1=17, max_bars=12):
    rng = np.random.default_rng(seed); n = len(d["c"])
    e = np.where((rng.random(n) < p) & sess(d, h0, h1), rng.choice([-1, 1], n), 0).astype(int)
    return dict(entry=e, stop_dist=I(d)["atr"] * sl_atr, tp_mult=tp_r, max_bars=max_bars)

def run_one(sym, tf, fn, slip=0.0, **kw):
    d = load_scalp(sym, tf); gate = kw.pop("gate", None); cfg = fn(d, **kw)
    if gate is not None: cfg["max_spread_frac"] = gate
    if slip:
        d = dict(d); d["sp"] = d["sp"] * (1 + slip)
    trs = simulate(d, cfg.pop("entry"), cfg.pop("stop_dist"), **cfg)
    return d, trs

def segments(d, fr=(0.5, 0.75)):
    t = d["t"]; return t[int(len(t) * fr[0])], t[int(len(t) * fr[1])]

def run(syms, tf, fn, slip=0.0, **kw):
    seg = {"train": [], "val": [], "final": []}; per = {}
    for s in syms:
        d, trs = run_one(s, tf, fn, slip, **kw); c1, c2 = segments(d); tt = {"train": [], "val": [], "final": []}
        for x in trs:
            k = "train" if x[0] < c1 else "val" if x[0] < c2 else "final"
            seg[k].append(x[2]); tt[k].append(x[2])
        per[s] = {k: (len(v), float(np.mean(v)) if v else 0.0) for k, v in tt.items()}
    return seg, per

def fmt(r):
    s = stats(r); return f"n{s['n']:5d} {s['exp']:+.3f} t{s['t']:+.1f}"
