import json
import os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

TF_SEC = {"M15": 900, "H1": 3600, "H4": 14400}
_cache = {}


def load(sym, tf):
    key = (sym, tf)
    if key in _cache:
        return _cache[key]
    d = json.load(open(os.path.join(os.environ.get("RESEARCH_DATA", "data"), f"{sym}.json")))
    b = d["tf"][tf]
    t = np.array(b["time"], dtype=np.int64)
    o, h, l, c = (np.array(b[k], dtype=float) for k in ("open", "high", "low", "close"))
    sp = np.array(b["spread"], dtype=float)
    nz = sp[sp > 0]
    recent = np.median(nz[-3000:]) if len(nz) else 0.0
    sp = np.where(sp > 0, sp, recent) * d["point"]  # price units; zeros (unrecorded history) get the recent median
    out = dict(sym=sym, tf=tf, t=t, o=o, h=h, l=l, c=c, sp=sp, point=d["point"], tick_size=d["tick_size"],
               tick_value=d["tick_value"], vmin=d["vmin"], vstep=d["vstep"])
    _cache[key] = out
    return out


def ema(x, n):
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def wilder(x, n):
    out = np.full(len(x), np.nan)
    out[n - 1] = np.nanmean(x[:n])
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def sma(x, n):
    out = np.full(len(x), np.nan)
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def true_range(h, l, c):
    pc = np.concatenate(([c[0]], c[:-1]))
    return np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])


def atr(d, n=14):
    return wilder(true_range(d["h"], d["l"], d["c"]), n)


def rsi(c, n=14):
    dl = np.diff(c, prepend=c[0])
    g = wilder(np.where(dl > 0, dl, 0.0), n)
    ls = wilder(np.where(dl < 0, -dl, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + g / ls)
    out[(ls == 0) & (g > 0)] = 100.0
    out[(ls == 0) & (g == 0)] = 50.0
    return out


def adx(d, n=14):
    h, l, c = d["h"], d["l"], d["c"]
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(d, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100 * wilder(pdm, n) / a
        mdi = 100 * wilder(mdm, n) / a
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.nan_to_num(dx)
    out = np.full(len(c), np.nan)
    s = n * 2 - 1
    if len(c) > s:
        out[s] = dx[n:s + 1].mean()
        for i in range(s + 1, len(c)):
            out[i] = (out[i - 1] * (n - 1) + dx[i]) / n
    return out, pdi, mdi


def roll_max_prev(x, n):
    """max of x over the n bars BEFORE each bar (excludes the bar itself)."""
    out = np.full(len(x), np.nan)
    out[n:] = swv(x, n).max(axis=1)[:-1]
    return out


def roll_min_prev(x, n):
    out = np.full(len(x), np.nan)
    out[n:] = swv(x, n).min(axis=1)[:-1]
    return out


def simulate(d, entry, stop_dist, exit_long=None, exit_short=None, tp_mult=None, trail_mult=None, trail_atr=None,
             max_bars=None, reverse=False, max_spread_frac=0.25, start=250, flat_hours=None):
    """Event simulator. entry[i] in {+1,-1,0} decided at close of bar i; fill at open[i+1] (+spread).
    stop_dist[i] is the initial stop distance in price units. Stops are checked before targets inside a bar.
    exit_long/exit_short[i]: close-based exit signals executed at open[i+1].
    trail_mult*trail_atr[i]: chandelier trailing stop distance. Returns list of trade tuples."""
    o, h, l, c, t, sp = d["o"], d["h"], d["l"], d["c"], d["t"], d["sp"]
    n = len(c)
    trades = []
    pos = None  # [dir, entry_px, sl, tp, risk, bars, extreme, entry_idx, spread]

    def close(px, j):
        dr, e, _, _, risk, _, _, ei, spr = pos
        trades.append((t[ei], t[j], (dr * (px - e) - spr) / risk, risk, spr, dr, e))

    for i in range(start, n - 1):
        if pos is not None:
            dr = pos[0]
            pos[5] += 1
            hit = None
            if dr == 1:
                if l[i] <= pos[2]:
                    hit = pos[2] if o[i] > pos[2] else o[i]
                elif pos[3] is not None and h[i] >= pos[3]:
                    hit = pos[3]
            else:
                if h[i] >= pos[2]:
                    hit = pos[2] if o[i] < pos[2] else o[i]
                elif pos[3] is not None and l[i] <= pos[3]:
                    hit = pos[3]
            if hit is not None:
                close(hit, i)
                pos = None
            if pos is not None and trail_mult is not None:
                if dr == 1:
                    pos[6] = max(pos[6], h[i])
                    pos[2] = max(pos[2], pos[6] - trail_mult * trail_atr[i])
                else:
                    pos[6] = min(pos[6], l[i])
                    pos[2] = min(pos[2], pos[6] + trail_mult * trail_atr[i])
            if pos is not None:
                ex = (dr == 1 and exit_long is not None and exit_long[i]) or (dr == -1 and exit_short is not None and exit_short[i])
                if (max_bars is not None and pos[5] >= max_bars) or ex or (entry[i] == -dr and reverse):
                    close(o[i + 1], i)
                    pos = None
        if pos is None and entry[i] != 0 and np.isfinite(stop_dist[i]) and stop_dist[i] > 0:
            dr = entry[i]
            s = sp[i + 1]
            if s > max_spread_frac * stop_dist[i]:
                continue
            if flat_hours is not None and (t[i + 1] // 3600) % 24 in flat_hours:
                continue
            e = o[i + 1]
            risk = stop_dist[i]
            pos = [dr, e, e - dr * risk, (e + dr * risk * tp_mult) if tp_mult else None, risk, 0, e, i + 1, s]
    if pos is not None:
        close(c[n - 1], n - 1)
    return trades


def stats(R):
    R = np.asarray(R, dtype=float)
    if len(R) == 0:
        return dict(n=0, exp=0.0, win=0.0, t=0.0, pf=0.0)
    w = R[R > 0].sum()
    ls = -R[R < 0].sum()
    se = R.std(ddof=1) / np.sqrt(len(R)) if len(R) > 1 else np.inf
    return dict(n=len(R), exp=float(R.mean()), win=float((R > 0).mean()), t=float(R.mean() / se) if se > 0 else 0.0,
                pf=float(w / ls) if ls > 0 else 99.0)


def split_time(d, frac=0.6):
    return d["t"][int(len(d["t"]) * frac)]


def portfolio(trade_lists, specs, balance=100.0, risk_frac=0.01, max_risk_cap=0.04, max_open=6, t_from=None, t_to=None,
              max_lot=1.0):
    """trade_lists: {sym: [trades]}. Simulates one shared account. Returns dict of results."""
    ev = []
    for sym, trs in trade_lists.items():
        for tr in trs:
            if t_from is not None and tr[0] < t_from:
                continue
            if t_to is not None and tr[0] >= t_to:
                continue
            ev.append((tr[0], 1, sym, tr))
            ev.append((tr[1], 0, sym, tr))
    ev.sort(key=lambda x: (x[0], x[1]))  # exits (0) before entries (1) at equal times
    eq = balance
    peak = eq
    maxdd = 0.0
    open_ = {}
    taken = skipped = wins = 0
    min_eq = eq
    per_sym = {}
    curve = []
    for ts, kind, sym, tr in ev:
        sp = specs[sym]
        if kind == 1:
            if len(open_) >= max_open or eq < 5:
                skipped += 1
                continue
            risk = tr[3]
            lpl = risk / sp["tick_size"] * sp["tick_value"]  # loss per 1.0 lot at the stop
            lot = np.floor(eq * risk_frac / lpl / sp["vstep"] + 1e-9) * sp["vstep"]
            if lot < sp["vmin"]:
                if sp["vmin"] * lpl <= max_risk_cap * eq:
                    lot = sp["vmin"]
                else:
                    skipped += 1
                    continue
            lot = min(lot, max_lot)
            open_[id(tr)] = (lot, lpl)
        else:
            if id(tr) not in open_:
                continue
            lot, lpl = open_.pop(id(tr))
            pnl = tr[2] * lot * lpl
            eq += pnl
            taken += 1
            wins += pnl > 0
            per_sym.setdefault(sym, []).append(pnl)
            peak = max(peak, eq)
            maxdd = max(maxdd, (peak - eq) / peak)
            min_eq = min(min_eq, eq)
            curve.append((ts, eq))
    return dict(final=eq, ret=eq / balance - 1, maxdd=maxdd, taken=taken, skipped=skipped, win=wins / max(taken, 1),
                min_eq=min_eq, per_sym={k: (len(v), round(sum(v), 2)) for k, v in per_sym.items()}, curve=curve)
