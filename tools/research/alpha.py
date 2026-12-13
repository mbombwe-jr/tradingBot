"""Statistical forecast ("alpha") for very short horizons, and a cost-aware trading rule on top of it.

Model: ridge regression of the volatility-normalised forward return (next open -> open h bars later) on features
known at the close of the current bar: own returns over 1..36 bars, signed-square shock terms, position in the
20-bar range, candle body, a volatility-regime interaction and the last-bar returns of related instruments.
Rule:  trade only when |forecast move| > kappa x spread; enter at the next open, exit after h bars.

    python alpha.py TF H group[,group...]      # fit on the first 60%, report on the next 20% (validation)
    FINAL=1 python alpha.py TF H group KAPPA   # refit on the first 80%, report ONCE on the last 20% (held out)

Env: SPREAD_MULT (default 1.0) scales the recorded minimum spread to a realistic one (see cost_model.py live).
"""
import os, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from qlib import load, true_range
from market_stats import BAR, returns, ewma_vol
from shock_study import follow_trades

GROUPS = {
    "indices": ["USTECm", "US500m", "US30m"],
    "metals": ["XAUUSDm", "XAGUSDm"],
    "crypto": ["BTCUSDm", "ETHUSDm"],
    "fx": ["EURUSDm", "GBPUSDm", "USDJPYm"],
    "fx2": ["EURCADm", "AUDJPYm", "EURJPYm"],
    "oil": ["USOILm"],
}
OWN_K = (1, 3, 6, 12, 36)
CLIP = 6.0


def kret(d, vol, k):
    c, t = d["c"], d["t"]
    z = np.zeros(len(c))
    z[k:] = np.log(c[k:] / c[:-k]) / (vol[k:] * np.sqrt(k))
    z[k:][(t[k:] - t[:-k]) != k * BAR[d["tf"]]] = 0.0
    return np.clip(np.nan_to_num(z), -CLIP, CLIP)


def features(sym, tf, peers):
    d = load(sym, tf)
    r, ok = returns(d)
    vol = np.maximum(ewma_vol(r, ok), 1e-9)
    c, o, h, l = d["c"], d["o"], d["h"], d["l"]
    n = len(c)
    cols, names = [], []
    zs = {k: kret(d, vol, k) for k in OWN_K}
    for k in OWN_K:
        cols.append(zs[k]); names.append(f"z{k}")
    for k in (1, 6):
        cols.append(zs[k] * np.abs(zs[k]) / 3.0); names.append(f"shock{k}")
    pos = np.zeros(n)
    hi = swv(h, 20).max(axis=1); lo = swv(l, 20).min(axis=1)
    pos[19:] = np.where(hi > lo, (c[19:] - lo) / np.maximum(hi - lo, 1e-12) - 0.5, 0.0)
    cols.append(pos); names.append("rangepos")
    tr = true_range(d)
    cols.append(np.where(tr > 0, (c - o) / np.maximum(tr, 1e-12), 0.0)); names.append("body")
    a = np.abs(r)
    fast = ewma_vol(r, ok, 10)
    regime = np.clip(np.log(np.maximum(fast, 1e-12) / vol), -2, 2)
    cols.append(regime * zs[1]); names.append("regime_x_z1")
    for p in peers:
        dp = load(p, tf)
        rp, okp = returns(dp)
        zp = kret(dp, np.maximum(ewma_vol(rp, okp), 1e-9), 1)
        j = np.searchsorted(dp["t"], d["t"])
        j = np.clip(j, 0, len(dp["t"]) - 1)
        match = dp["t"][j] == d["t"]
        peer = np.where(match, zp[j], 0.0)
        cols.append(peer); names.append(f"{p[:-1]}_z1")
        cols.append(np.where(match, peer - zs[1], 0.0)); names.append(f"{p[:-1]}_rel")
    X = np.column_stack(cols)
    return d, X, names, vol


def target(d, vol, h):
    o, t, c = d["o"], d["t"], d["c"]
    n = len(o)
    y = np.full(n, np.nan)
    y[: n - 1 - h] = (o[1 + h:] - o[1:n - h]) / (c[: n - 1 - h] * vol[: n - 1 - h] * np.sqrt(h))
    gap = np.ones(n, bool)
    gap[: n - 1 - h] = (t[1 + h:] - t[: n - 1 - h]) != (h + 1) * BAR[d["tf"]]
    y[gap] = np.nan
    return y


def ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return dict(mu=mu, sd=sd, w=w, b=y.mean())


def predict(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]


def evaluate(sym, tf, h, peers, kappas, final=False, lam=0.02, spread_mult=1.0, warm=300):
    d, X, names, vol = features(sym, tf, peers)
    if spread_mult != 1.0:
        d = dict(d); d["sp"] = d["sp"] * spread_mult
    y = target(d, vol, h)
    n = len(y)
    a, b = (int(n * 0.8), n) if final else (int(n * 0.6), int(n * 0.8))
    fit = np.zeros(n, bool); fit[warm:a - h - 2] = True  # leave a gap so no target overlaps the test window
    fit &= np.isfinite(y)
    yc = np.clip(y, -CLIP, CLIP)
    m = ridge(X[fit], yc[fit], lam)
    pred = predict(m, X)
    test = np.zeros(n, bool); test[a:b] = True
    tv = test & np.isfinite(y)
    ic_in = np.corrcoef(pred[fit], yc[fit])[0, 1]
    ic_out = np.corrcoef(pred[tv], yc[tv])[0, 1]
    move = pred * d["c"] * vol * np.sqrt(h)  # forecast move in price units
    sp_next = np.concatenate((d["sp"][1:], d["sp"][-1:]))
    res = {}
    for kap in kappas:
        sig = np.where(np.abs(move) > kap * sp_next, np.sign(move), 0).astype(int)
        res[kap] = follow_trades(d, sig, h, a, b)
    days = (d["t"][b - 1] - d["t"][a]) / 86400.0
    return dict(sym=sym, ic_in=ic_in, ic_out=ic_out, n_test=int(tv.sum()), trades=res, days=days, model=m, names=names, d=d, vol=vol)


def line(tr, days):
    if len(tr) < 15:
        return f"n{len(tr):5d}        -          "
    net = tr[:, 1]; u = np.median(tr[:, 2])
    return f"n{len(tr):5d} {net.mean() / u:+5.2f}sp t{net.mean() / (net.std(ddof=1) / np.sqrt(len(net))):+4.1f} {len(tr) / max(days, 1):4.1f}/d"


if __name__ == "__main__":
    tf, h, groups = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    final = os.environ.get("FINAL") == "1"
    mult = float(os.environ.get("SPREAD_MULT", "1.0"))
    kappas = [float(sys.argv[4])] if len(sys.argv) > 4 else [0.5, 1.0, 1.5, 2.0]
    print(f"{tf} h={h} bars | {'HELD-OUT last 20%' if final else 'validation (60-80%)'} | spread x{mult} | IC = correlation(forecast, outcome)")
    print("symbol     IC fit   IC test  (z)   | " + " | ".join(f"kappa {k:<4}: trades  net/trade  t   per day" for k in kappas))
    for g in groups:
        for s in GROUPS[g]:
            peers = [p for p in GROUPS[g] if p != s]
            try:
                r = evaluate(s, tf, h, peers, kappas, final, spread_mult=mult)
            except FileNotFoundError:
                continue
            print(f"{s:9s} {r['ic_in']:+.4f}  {r['ic_out']:+.4f} ({r['ic_out'] * np.sqrt(r['n_test']):+5.1f}) | " + " | ".join(line(r["trades"][k], r["days"]) for k in kappas))
