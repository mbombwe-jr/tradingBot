"""Exit research for the score strategy: how should open profit be protected when the market turns before the target?

    python exit_study.py                 design (first 60%) and validation (next 20%), all variants
    FINAL=1 python exit_study.py NAME    one-shot on the last 20% for the chosen variant (plus the current exits)

Entries are the bot's (|score| >= 0.7 on a closed M5 bar, stop 1.5 ATR, one position per symbol, reverse on an opposite
signal). Only the exit changes. Inside a bar the stop is always checked first with the level from the previous bars,
so no variant can profit from knowing the order of the high and the low. Money is at the bot's lot sizes.

  tp X        take-profit at X times the stop distance R (the bot uses 1.5)
  trail       the bot's trailing stop: 2 ATR behind the best price
  be A        once the trade was +A R in profit, stop to entry + spread (break-even)
  lock A/G    once +A R in profit, the stop follows G x R behind the best price (ratchet)
  rev A/S     once +A R in profit: close at the next bar if the score no longer supports the trade (dir x score <= S)
"""
import os, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from qlib import load, usd_per_price_unit
from lib import ema, rsi, adx, sma, atr as ATR

LOTS = {"EURUSDm": 0.02, "GBPUSDm": 0.02, "AUDJPYm": 0.02, "EURCADm": 0.02, "XAUUSDm": 0.01, "BTCUSDm": 0.01}
_score = {}


def score_of(d):
    """bot/strategy.py, vectorised over closed bars. Returns (score, atr)."""
    key = (d["sym"], d["tf"])
    if key in _score:
        return _score[key]
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]
    n = len(c)
    e9, e21 = ema(c, 9), ema(c, 21)
    r = rsi(c)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    k = np.full(n, np.nan)
    hi = swv(h, 14).max(axis=1); lo = swv(l, 14).min(axis=1); span = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        k[13:] = np.where(span > 0, (c[13:] - lo) / span * 100, 50.0)
    dd = sma(np.nan_to_num(k, nan=50.0), 3)
    a_, pdi, mdi = adx(d)
    at = ATR(d)
    gap = e9 - e21; sg = np.sign(gap)
    crossed = np.zeros(n, bool)
    crossed[3:] = (sg[3:] != sg[2:-1]) | (sg[3:] != sg[1:-2]) | (sg[3:] != sg[:-3])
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
    _score[key] = (np.nan_to_num(score), at)
    return _score[key]


def run(d, tp=1.5, trail=2.0, be=None, lock=None, rev=None, thr=0.7, sl_mult=1.5, risk_cap_usd=5.0, lo=300, hi=None):
    """Returns list of (entry time, pnl in price units after spread, R, best open profit in R)."""
    score, at = score_of(d)
    o, h, l, c, t, sp = d["o"], d["h"], d["l"], d["c"], d["t"], d["sp"]
    n = len(c) if hi is None else hi
    usd = usd_per_price_unit(d, LOTS[d["sym"]])
    min_sl = 80 * d["meta"]["point"]
    out = []
    pos = None  # dir, entry, sl, tp, R, mfe, spread, t_in
    for i in range(lo, n - 1):
        want = 0
        if abs(score[i]) >= thr:
            want = 1 if score[i] > 0 else -1
        if pos is not None:
            dr, e, sl, tpx, R, mfe, spr, t_in = pos
            px = None
            if dr == 1:
                if l[i] <= sl:
                    px = sl if o[i] > sl else o[i]
                elif tpx is not None and h[i] >= tpx:
                    px = tpx
            else:
                if h[i] >= sl:
                    px = sl if o[i] < sl else o[i]
                elif tpx is not None and l[i] <= tpx:
                    px = tpx
            if px is None:
                best = h[i] if dr == 1 else l[i]
                mfe = max(mfe, dr * (best - e))
                new_sl = sl
                if trail:
                    cand = best - dr * max(at[i] * trail, min_sl)
                    new_sl = max(new_sl, cand) if dr == 1 else min(new_sl, cand)
                if be is not None and mfe >= be * R:
                    cand = e + dr * spr
                    new_sl = max(new_sl, cand) if dr == 1 else min(new_sl, cand)
                if lock is not None and mfe >= lock[0] * R:
                    cand = e + dr * (mfe - lock[1] * R)
                    new_sl = max(new_sl, cand) if dr == 1 else min(new_sl, cand)
                # a stop cannot sit beyond the current price; it would have filled at the close
                new_sl = min(new_sl, c[i]) if dr == 1 else max(new_sl, c[i])
                pos[2], pos[5] = new_sl, mfe
                if rev is not None and mfe >= rev[0] * R and dr * score[i] <= rev[1]:
                    px = o[i + 1]
                elif want == -dr:
                    px = o[i + 1]
            if px is not None:
                out.append((t_in, dr * (px - e) - spr, R, mfe / R))
                pos = None
        if pos is None and want != 0 and np.isfinite(at[i]):
            R = max(at[i] * sl_mult, min_sl)
            s = sp[i + 1]
            if s > 0.3 * R or R * usd > risk_cap_usd:
                continue
            e = o[i + 1]
            pos = [want, e, e - want * R, (e + want * R * tp) if tp else None, R, 0.0, s, t[i + 1]]
    return out, usd


VARIANTS = {
    "current (tp1.5+trail)": dict(),
    "tp 1.0": dict(tp=1.0),
    "tp 0.75": dict(tp=0.75),
    "be 0.5": dict(be=0.5),
    "be 0.75": dict(be=0.75),
    "be 1.0": dict(be=1.0),
    "lock 0.5/0.5": dict(lock=(0.5, 0.5)),
    "lock 0.75/0.5": dict(lock=(0.75, 0.5)),
    "lock 1.0/0.5": dict(lock=(1.0, 0.5)),
    "lock 0.75/0.35": dict(lock=(0.75, 0.35)),
    "rev 0.3/0": dict(rev=(0.3, 0.0)),
    "rev 0.5/0": dict(rev=(0.5, 0.0)),
    "rev 0.5/0.2": dict(rev=(0.5, 0.2)),
    "rev 0.75/0.2": dict(rev=(0.75, 0.2)),
    "be 0.5 + rev 0.5/0.2": dict(be=0.5, rev=(0.5, 0.2)),
    "lock 0.75/0.5 + rev 0.5/0.2": dict(lock=(0.75, 0.5), rev=(0.5, 0.2)),
    "no tp, lock 0.75/0.5": dict(tp=None, lock=(0.75, 0.5)),
    "no tp, lock 0.75/0.5 + rev 0.5/0.2": dict(tp=None, lock=(0.75, 0.5), rev=(0.5, 0.2)),
    "tp 3.0, lock 0.75/0.5 + rev 0.5/0.2": dict(tp=3.0, lock=(0.75, 0.5), rev=(0.5, 0.2)),
    "tp 3.0, lock 0.5/0.5 + rev 0.5/0.2": dict(tp=3.0, lock=(0.5, 0.5), rev=(0.5, 0.2)),
}
SYMS = ["EURUSDm", "GBPUSDm", "AUDJPYm", "EURCADm", "XAUUSDm"]


def cell(p):
    p = np.asarray(p, float)
    if len(p) < 10:
        return f"n{len(p):5d}       -            "
    return f"n{len(p):5d} ${p.mean():+.3f} t{p.mean() / (p.std(ddof=1) / np.sqrt(len(p))):+5.1f} win{np.mean(p > 0):4.0%}"


if __name__ == "__main__":
    final = os.environ.get("FINAL") == "1"
    names = (["current (tp1.5+trail)"] + sys.argv[1:]) if final else [v for v in VARIANTS if os.environ.get("VAR", "") in v]
    syms = SYMS + (["BTCUSDm"] if final else [])
    print(("HELD-OUT last 20%" if final else "design (first 60%) | validation (next 20%)") + ": $ per trade at the bot's lot sizes, spread charged")
    for name in names:
        seg = {"a": [], "b": [], "c": []}
        per = {}
        for s in syms:
            d = load(s, "M5")
            tr, usd = run(d, **VARIANTS[name])
            tt = d["t"]; c1, c2 = tt[int(len(tt) * 0.6)], tt[int(len(tt) * 0.8)]
            for t_in, pnl, R, mfe in tr:
                k = "a" if t_in < c1 else "b" if t_in < c2 else "c"
                if s != "BTCUSDm":
                    seg[k].append(pnl * usd)
                per.setdefault(s, {"a": [], "b": [], "c": []})[k].append(pnl * usd)
        if final:
            print(f"{name:36s} pooled {cell(seg['c'])} total ${np.sum(seg['c']):+8.2f} | " + " ".join(f"{s[:6]} {np.mean(per[s]['c']) if per[s]['c'] else 0:+.3f}" for s in syms))
        else:
            print(f"{name:36s} {cell(seg['a'])} | {cell(seg['b'])} | val by symbol: " + " ".join(f"{s[:6]} {np.mean(per[s]['b']):+.3f}" for s in syms))
