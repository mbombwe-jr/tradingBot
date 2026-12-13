"""Where is there any predictability, and is it bigger than the cost of trading it?

    python market_stats.py vr TF SYM...        variance-ratio profile (VR<1: mean reversion, VR>1: momentum) with robust z
    python market_stats.py cond TF SYM...      forward move after a stretched move, net of spread (in spreads and in t-stats)
    python market_stats.py tod TF SYM...       time-of-day drift, with split-half stability
    python market_stats.py leadlag TF A B ...  does A's last bar predict B's next bar (and vice versa)

All statistics use only bars that are contiguous in time (no session gaps inside a window), and every forward
return is measured from the NEXT bar's open, i.e. what a bot acting on a closed bar could actually get.
"""
import sys
import numpy as np
from qlib import load

BAR = {"M1": 60, "M5": 300, "M15": 900, "H1": 3600}


def returns(d):
    """1-bar log returns and a mask that is False where the bar follows a gap."""
    c, t = d["c"], d["t"]
    r = np.zeros(len(c))
    r[1:] = np.diff(np.log(c))
    ok = np.zeros(len(c), bool)
    ok[1:] = np.diff(t) == BAR[d["tf"]]
    return r, ok


def ewma_vol(r, ok, span=200):
    a = 2.0 / (span + 1)
    v = np.empty(len(r))
    cur = np.nanvar(r[ok][:span]) if ok.sum() > span else 1e-12
    for i in range(len(r)):
        v[i] = cur  # uses information up to i-1 only
        if ok[i]:
            cur = (1 - a) * cur + a * r[i] * r[i]
    return np.sqrt(v)


def variance_ratio(r, ok, q):
    """Lo-MacKinlay VR(q) with the heteroskedasticity-robust z statistic, on contiguous windows only."""
    x = np.where(ok, r, np.nan)
    cs = np.nancumsum(np.nan_to_num(x))
    bad = np.cumsum(~ok)
    rq = cs[q:] - cs[:-q]
    valid = (bad[q:] - bad[:-q]) == 0
    rq = rq[valid]
    r1 = r[ok]
    mu = r1.mean()
    v1 = ((r1 - mu) ** 2).mean()
    vq = ((rq - q * mu) ** 2).mean() / q
    vr = vq / v1
    e2 = (r1 - mu) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = (e2[j:] * e2[:-j]).sum() / (e2.sum() ** 2)
        theta += (2.0 * (q - j) / q) ** 2 * delta
    return vr, (vr - 1) / np.sqrt(theta)


def session_mask(d, h0, h1):
    hr = (d["t"] // 3600) % 24
    return (hr >= h0) & (hr < h1) if h0 < h1 else (hr >= h0) | (hr < h1)


def cmd_vr(tf, syms):
    qs = (2, 5, 10, 30, 60) if tf == "M1" else (2, 3, 6, 12, 36)
    print(f"{tf} variance ratios VR(q) [robust z]   (q in bars)   + lag-1 autocorrelation of returns")
    print("symbol     bars     " + "".join(f"q={q:<14d}" for q in qs) + "rho1")
    for s in syms:
        d = load(s, tf)
        r, ok = returns(d)
        cells = []
        for q in qs:
            vr, z = variance_ratio(r, ok, q)
            cells.append(f"{vr:5.3f} [{z:+5.1f}]   ")
        both = ok[1:] & ok[:-1]
        rho = np.corrcoef(r[1:][both], r[:-1][both])[0, 1]
        print(f"{s:9s} {ok.sum():6d}   " + "".join(cells) + f"{rho:+.4f}")


def forward(d, h):
    """Return from next bar's open to the open h bars later, and a validity mask."""
    o, t = d["o"], d["t"]
    n = len(o)
    f = np.full(n, np.nan)
    f[: n - 1 - h] = o[1 + h:] - o[1:n - h]
    valid = np.zeros(n, bool)
    valid[: n - 1 - h] = (t[1 + h:] - t[: n - 1 - h]) == (h + 1) * BAR[d["tf"]]
    return f, valid


def cmd_cond(tf, syms, k_list=(1, 3, 12), h_list=(1, 3, 12), sessions=None):
    print(f"{tf}: after a k-bar move of |z| sigma, FADE it for h bars (entry at next open). 'gross' = mean move captured, "
          f"'net' = after the recorded spread, both in units of that spread; t = t-stat of net.")
    for s in syms:
        d = load(s, tf)
        r, ok = returns(d)
        vol = ewma_vol(r, ok)
        c = d["c"]
        sp_next = np.concatenate((d["sp"][1:], d["sp"][-1:]))
        sess = sessions or (("all", 0, 24),)
        for name, h0, h1 in sess:
            sm = session_mask(d, h0, h1)
            for k in k_list:
                z = np.full(len(c), np.nan)
                z[k:] = np.log(c[k:] / c[:-k]) / (vol[k:] * np.sqrt(k))
                gapless = np.zeros(len(c), bool)
                gapless[k:] = (d["t"][k:] - d["t"][:-k]) == k * BAR[tf]
                for h in h_list:
                    f, valid = forward(d, h)
                    line = f"{s:8s} {name:5s} k={k:<2d} h={h:<2d}"
                    for lo, hi in ((1.5, 2.5), (2.5, 4.0), (4.0, 99)):
                        m = valid & gapless & sm & (np.abs(z) >= lo) & (np.abs(z) < hi)
                        if m.sum() < 40:
                            line += f" | z{lo:.1f}+ n{m.sum():5d}        -      "
                            continue
                        gross = -np.sign(z[m]) * f[m]
                        net = gross - sp_next[m]
                        u = np.median(sp_next[m])
                        line += f" | z{lo:.1f}+ n{m.sum():5d} gross{gross.mean() / u:+5.2f} net{net.mean() / u:+5.2f} t{net.mean() / (net.std(ddof=1) / np.sqrt(m.sum())):+5.1f}"
                    print(line)


def cmd_tod(tf, syms, bins_per_hour=2):
    print(f"{tf}: time-of-day drift per {60 // bins_per_hour}-minute slot. Shown: slots whose mean return has the same sign in both "
          f"halves of the sample with |t|>2 overall. 'x spread' = mean drift / recorded spread.")
    for s in syms:
        d = load(s, tf)
        r, ok = returns(d)
        t = d["t"]
        slot = ((t % 86400) // (3600 // bins_per_hour)).astype(int)
        half = np.arange(len(t)) < len(t) // 2
        day = t // 86400
        rows = []
        means = [[], []]
        for b in range(24 * bins_per_hour):
            m = ok & (slot == b)
            if m.sum() < 200:
                means[0].append(np.nan)
                means[1].append(np.nan)
                continue
            # sum returns inside the slot per day -> one observation per day
            def daily(mask):
                dd, inv = np.unique(day[mask], return_inverse=True)
                return np.bincount(inv, weights=r[mask])
            a, b2, al = daily(m & half), daily(m & ~half), daily(m)
            means[0].append(a.mean())
            means[1].append(b2.mean())
            tt = al.mean() / (al.std(ddof=1) / np.sqrt(len(al)))
            px = np.median(d["c"][m])
            spread_ret = np.median(d["sp"][m]) / px
            if abs(tt) > 2 and np.sign(a.mean()) == np.sign(b2.mean()):
                rows.append((b, al.mean() * 1e4, tt, al.mean() / spread_ret, len(al)))
        m0, m1 = np.array(means[0]), np.array(means[1])
        good = np.isfinite(m0) & np.isfinite(m1)
        stab = np.corrcoef(m0[good], m1[good])[0, 1] if good.sum() > 5 else np.nan
        desc = ", ".join(f"{b // bins_per_hour:02d}:{(b % bins_per_hour) * (60 // bins_per_hour):02d} {bp:+.2f}bp t{tt:+.1f} ({x:+.2f}x spread)" for b, bp, tt, x, n in rows)
        print(f"{s:8s} split-half correlation of the slot profile {stab:+.2f} | {desc or 'no stable slot'}")


def cmd_leadlag(tf, syms):
    print(f"{tf}: corr( A's bar return at t , B's bar return at t+1 )  [same-bar correlation in brackets]")
    data = {s: load(s, tf) for s in syms}
    rets = {}
    for s, d in data.items():
        r, ok = returns(d)
        rets[s] = dict(zip(d["t"][ok].tolist(), r[ok].tolist()))
    for a in syms:
        for b in syms:
            if a == b:
                continue
            ta = np.array(sorted(set(rets[a]) & {t - BAR[tf] for t in rets[b]}))
            if len(ta) < 1000:
                continue
            x = np.array([rets[a][t] for t in ta])
            y = np.array([rets[b][t + BAR[tf]] for t in ta])
            same = [t for t in ta if t in rets[b]]
            c0 = np.corrcoef([rets[a][t] for t in same], [rets[b][t] for t in same])[0, 1]
            c1 = np.corrcoef(x, y)[0, 1]
            print(f"  {a:8s} -> {b:8s} {c1:+.4f} (z {c1 * np.sqrt(len(x)):+5.1f}, n {len(x)})  [{c0:+.2f}]")


if __name__ == "__main__":
    cmd, tf, syms = sys.argv[1], sys.argv[2], sys.argv[3:]
    import os
    if cmd == "cond":
        ks = tuple(int(x) for x in os.environ.get("K", "1,3,12").split(","))
        hs = tuple(int(x) for x in os.environ.get("H", "1,3,12").split(","))
        cmd_cond(tf, syms, ks, hs)
    else:
        {"vr": cmd_vr, "tod": cmd_tod, "leadlag": cmd_leadlag}[cmd](tf, syms)
