"""Diagnostics for one alpha model on the VALIDATION window (60-80%); never touches the held-out last 20%.

    python alpha_diag.py SYM TF H KAPPA group
"""
import sys
import numpy as np
import alpha as A
from market_stats import BAR
from shock_study import follow_trades


def run(sym, tf, h, kap, group, keep=None, delay=0, mult=1.0, lam=0.02, window=(0.6, 0.8), fit_to=0.6):
    peers = [p for p in A.GROUPS[group] if p != sym]
    d, X, names, vol = A.features(sym, tf, peers)
    if keep is not None:
        cols = [i for i, nme in enumerate(names) if keep(nme)]
        X, names = X[:, cols], [names[i] for i in cols]
    y = A.target(d, vol, h)
    n = len(y)
    a, b = int(n * window[0]), int(n * window[1])
    fit = np.zeros(n, bool); fit[300:int(n * fit_to) - h - 2] = True
    fit &= np.isfinite(y)
    yc = np.clip(y, -A.CLIP, A.CLIP)
    m = A.ridge(X[fit], yc[fit], lam)
    pred = A.predict(m, X)
    tv = np.zeros(n, bool); tv[a:b] = True; tv &= np.isfinite(y)
    ic = np.corrcoef(pred[tv], yc[tv])[0, 1]
    dd = dict(d); dd["sp"] = d["sp"] * mult
    move = pred * d["c"] * vol * np.sqrt(h)
    sp_next = np.concatenate((dd["sp"][1:], dd["sp"][-1:]))
    sig = np.where(np.abs(move) > kap * sp_next, np.sign(move), 0).astype(int)
    if delay:  # act `delay` bars late: the signal of bar i is executed as if it came from bar i+delay
        sig = np.concatenate((np.zeros(delay, int), sig[:-delay]))
    tr = follow_trades(dd, sig, h, a, b)
    return dict(ic=ic, icz=ic * np.sqrt(tv.sum()), tr=tr, m=m, names=names, d=dd, days=(d["t"][b - 1] - d["t"][a]) / 86400)


def fmt(r):
    tr = r["tr"]
    if len(tr) < 15:
        return f"IC {r['ic']:+.4f} (z{r['icz']:+5.1f}) | n{len(tr):4d} -"
    net = tr[:, 1]; u = np.median(tr[:, 2])
    return f"IC {r['ic']:+.4f} (z{r['icz']:+5.1f}) | n{len(tr):4d} net {net.mean() / u:+5.2f} spreads t{net.mean() / (net.std(ddof=1) / np.sqrt(len(net))):+4.1f} win {np.mean(net > 0):.0%}"


if __name__ == "__main__":
    sym, tf, h, kap, group = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    base = run(sym, tf, h, kap, group)
    print(f"{sym} {tf} h={h} kappa={kap}: validation   {fmt(base)}")
    w = base["m"]["w"]
    print("  standardized weights: " + ", ".join(f"{n} {x:+.3f}" for n, x in sorted(zip(base["names"], w), key=lambda p: -abs(p[1]))))
    peer = lambda nme: nme.endswith("_z1") or nme.endswith("_rel")
    print(f"  own-price features only      {fmt(run(sym, tf, h, kap, group, keep=lambda n: not peer(n)))}")
    print(f"  peer (lead-lag) features only {fmt(run(sym, tf, h, kap, group, keep=peer))}")
    for dl in (1, 2):
        print(f"  entry delayed by {dl} bar(s)      {fmt(run(sym, tf, h, kap, group, delay=dl))}")
    for mult in (1.5, 2.0, 3.0):
        print(f"  spread x{mult}                   {fmt(run(sym, tf, h, kap, group, mult=mult))}")
    print(f"  design window (in-sample)    {fmt(run(sym, tf, h, kap, group, window=(0.0, 0.6)))}")
    tr = base["tr"]
    if len(tr):
        hr = ((tr[:, 0] // 3600) % 24).astype(int); u = np.median(tr[:, 2])
        print("  by entry hour (UTC): " + " ".join(f"{x:02d}h:n{(hr == x).sum()}/{tr[hr == x, 1].sum() / u:+.0f}sp" for x in range(24) if (hr == x).sum()))
        mn = ((tr[:, 0] // 60) % 60).astype(int)
        print("  by minute-of-hour:   " + " ".join(f":{x:02d} n{(mn == x).sum()}/{tr[mn == x, 1].sum() / u:+.0f}sp" for x in range(0, 60, 5) if (mn == x).sum()))
        srt = np.sort(tr[:, 1])[::-1] / u
        print(f"  total {tr[:, 1].sum() / u:+.0f} spreads; top 5 trades contribute {srt[:5].sum():+.0f}, top 20 {srt[:20].sum():+.0f}; median trade {np.median(tr[:, 1]) / u:+.2f}")
        day = (tr[:, 0] // 86400).astype(int)
        dsum = np.array([tr[day == x, 1].sum() for x in np.unique(day)]) / u
        print(f"  {len(dsum)} trading days: {np.mean(dsum > 0):.0%} positive, best day {dsum.max():+.0f}, worst {dsum.min():+.0f}")
