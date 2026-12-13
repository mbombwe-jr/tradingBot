"""Event study: after a k-bar move of at least `theta` sigma, FOLLOW it for h bars (entry at next open, time exit).

    python shock_study.py TF SYM...          design (first 60%) and validation (next 20%) only; the last 20% is never read here

Events are de-clustered: once a trade is open, new triggers are ignored until it is closed, so n counts independent
trades. 'net' is the mean P&L after the recorded spread in units of that spread; t is its t-statistic.
"""
import os, sys
import numpy as np
from qlib import load
from market_stats import BAR, returns, ewma_vol

SPLIT = (0.6, 0.8)


def z_score(d, k, vol=None):
    r, ok = returns(d)
    vol = ewma_vol(r, ok) if vol is None else vol
    c, t = d["c"], d["t"]
    z = np.full(len(c), np.nan)
    z[k:] = np.log(c[k:] / c[:-k]) / (vol[k:] * np.sqrt(k))
    z[k:][(t[k:] - t[:-k]) != k * BAR[d["tf"]]] = np.nan
    return z, vol


def follow_trades(d, sig, h, lo=0, hi=None):
    """sig[i] in {-1,0,1} at the close of bar i. Enter at open[i+1] (+spread), exit at open[i+1+h]. Non-overlapping.
    Returns arrays: entry time, net P&L (price units), spread paid, direction."""
    o, t, sp = d["o"], d["t"], d["sp"]
    n = len(o)
    hi = n if hi is None else hi
    out = []
    i = lo
    bar = BAR[d["tf"]]
    idx = np.flatnonzero(sig[lo:hi] != 0) + lo
    nxt = 0
    for i in idx:
        if i < nxt or i + 1 + h >= n:
            continue
        if t[i + 1 + h] - t[i] != (h + 1) * bar:  # a session gap inside the holding period: skip
            continue
        s = sp[i + 1]
        out.append((t[i + 1], sig[i] * (o[i + 1 + h] - o[i + 1]) - s, s, sig[i]))
        nxt = i + 1 + h
    return np.array(out, dtype=float).reshape(-1, 4)


def summarize(tr):
    if len(tr) < 20:
        return f"n{len(tr):4d}      -      "
    net = tr[:, 1]
    u = np.median(tr[:, 2])
    return f"n{len(tr):4d} {net.mean() / u:+5.2f} t{net.mean() / (net.std(ddof=1) / np.sqrt(len(net))):+4.1f}"


def session(d, name):
    hr = (d["t"] // 3600) % 24
    return {"all": np.ones(len(hr), bool), "eu": (hr >= 7) & (hr < 13), "us": (hr >= 13) & (hr < 20), "off": (hr >= 20) | (hr < 7)}[name]


if __name__ == "__main__":
    tf, syms = sys.argv[1], sys.argv[2:]
    ks = [int(x) for x in os.environ.get("K", "1,3,6").split(",")]
    hs = [int(x) for x in os.environ.get("H", "1,3,6,12").split(",")]
    print(f"{tf} FOLLOW a k-bar shock for h bars: net in spreads [design | validation]")
    for s in syms:
        d = load(s, tf)
        n = len(d["c"])
        a, b = int(n * SPLIT[0]), int(n * SPLIT[1])
        vol = None
        for sess in ("all", "us", "eu", "off"):
            sm = session(d, sess)
            for k in ks:
                z, vol = z_score(d, k, vol)
                for th in (3.0, 4.0):
                    sig = np.where(sm & (np.abs(z) >= th), np.sign(z), 0).astype(int)
                    sig[np.isnan(z)] = 0
                    line = f"{s:8s} {sess:3s} k={k:<2d} z>={th:.0f} "
                    for h in hs:
                        line += f"| h={h:<2d} {summarize(follow_trades(d, sig, h, 0, a))} | {summarize(follow_trades(d, sig, h, a, b))} "
                    print(line)
