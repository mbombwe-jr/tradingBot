"""One-shot held-out test of the single candidate chosen on validation data.

    python alpha_final.py SYM TF H KAPPA group LIVE_SPREAD_RATIO

Refits on the first 80% and trades the last 20% (never used for design). Also: execution-delay check with M1 bars,
a random-timing control, cost stress, and a $100 account at the minimum lot.
"""
import sys
import numpy as np
import alpha as A
from alpha_diag import run, fmt
from qlib import load, usd_per_price_unit
from shock_study import follow_trades


def m1_delay(sym, tr, hold=300):
    """Re-price each trade with M1 bars: enter `delay` seconds after the signal, exit at signal time + hold."""
    d1 = load(sym, "M1")
    idx = {int(t): i for i, t in enumerate(d1["t"])}
    out = {}
    for delay in (0, 60, 120):
        res = []
        for t_entry, _, _, direction in tr:
            i, j = idx.get(int(t_entry) + delay), idx.get(int(t_entry) + hold)
            if i is None or j is None:
                continue
            res.append((direction * (d1["o"][j] - d1["o"][i]) - d1["sp"][i], d1["sp"][i]))
        out[delay] = np.array(res).reshape(-1, 2)
    return out


if __name__ == "__main__":
    sym, tf, h, kap, group, live = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], float(sys.argv[6])
    W = dict(window=(0.8, 1.0), fit_to=0.8)
    print(f"CANDIDATE {sym} {tf}: forecast next {h} bar(s), trade when |forecast| > {kap} x spread. Fit on first 80%, tested on the last 20%.")
    base = run(sym, tf, h, kap, group, **W)
    print(f"  recorded (minimum) spread      {fmt(base)}   [{len(base['tr']) / max(base['days'], 1):.1f} trades/day over {base['days']:.0f} days]")
    for mult in sorted({live, 1.5, 2.0, 3.0}):
        tag = " <- live-calibrated" if mult == live else ""
        print(f"  spread x{mult:<4}                   {fmt(run(sym, tf, h, kap, group, mult=mult, **W))}{tag}")
    print(f"  entry one bar late             {fmt(run(sym, tf, h, kap, group, delay=1, **W))}")
    tr, d = base["tr"], base["d"]
    u = np.median(tr[:, 2]) if len(tr) else 1.0

    # random-timing control: same number of trades, same hour-of-day mix, random direction
    rng = np.random.default_rng(7)
    n = len(d["c"]); a = int(n * 0.8)
    hours = ((tr[:, 0] // 3600) % 24).astype(int)
    hr_all = (d["t"] // 3600) % 24
    ctrl = []
    for _ in range(300):
        sig = np.zeros(n, int)
        for hh in np.unique(hours):
            cand = np.flatnonzero((hr_all[a:n - h - 2] == hh)) + a
            pick = rng.choice(cand, size=min((hours == hh).sum(), len(cand)), replace=False)
            sig[pick] = rng.choice([-1, 1], size=len(pick))
        c = follow_trades(d, sig, h, a, n)
        ctrl.append(c[:, 1].mean() / u if len(c) else 0.0)
    ctrl = np.array(ctrl)
    mine = tr[:, 1].mean() / u if len(tr) else 0.0
    print(f"  random-timing control (300 runs, same hours): mean {ctrl.mean():+.2f} sd {ctrl.std():.2f} spreads; strategy {mine:+.2f} beats {np.mean(ctrl < mine):.0%}")

    if len(tr):
        srt = np.sort(tr[:, 1])[::-1] / u
        print(f"  total {tr[:, 1].sum() / u:+.0f} spreads over {len(tr)} trades; top 5 trades {srt[:5].sum():+.0f}, worst 5 {srt[-5:].sum():+.0f}; median trade {np.median(tr[:, 1]) / u:+.2f}")
        try:
            md = m1_delay(sym, tr, hold=h * A.BAR[tf])
            for delay, r in md.items():
                if len(r) >= 15:
                    uu = np.median(r[:, 1])
                    print(f"  M1 re-pricing, entry {delay:3d}s after the bar closes: n{len(r):4d} net {r[:, 0].mean() / uu:+5.2f} spreads t{r[:, 0].mean() / (r[:, 0].std(ddof=1) / np.sqrt(len(r))):+4.1f}")
        except FileNotFoundError:
            pass
        usd = usd_per_price_unit(d)
        for mult in sorted({1.0, live, 2.0}):
            r = run(sym, tf, h, kap, group, mult=mult, **W)["tr"]
            if not len(r):
                continue
            pnl = r[:, 1] * usd
            eq = 100 + np.cumsum(pnl)
            peak = np.maximum.accumulate(np.concatenate(([100.0], eq)))[1:]
            print(f"  $100 account, min lot {d['meta']['volume_min']}, spread x{mult}: {len(r)} trades, end ${eq[-1]:.2f}, avg ${pnl.mean():+.3f}/trade (sd ${pnl.std():.2f}), "
                  f"worst trade ${pnl.min():.2f}, max drawdown ${np.max(peak - eq):.2f}")
