"""Time-of-day effect check: JPY pairs in the 02:30-03:00 UTC slot (11:30 Tokyo).

    python tod_study.py profile SYM...     M15 slot profile 01:00-04:30 UTC with the recorded spread, first 80% of the data only
    python tod_study.py trade SYM...       buy at 02:30, sell at 03:00, net of spread, by year (first 80% only)
    python tod_study.py final SYM...       one-shot test on the last 20%
    python tod_study.py presample SYM...   independent 2018-2022 H1 data (JSON from fetch_history.py): the 02:00-03:00 hour
"""
import json, os, sys
import numpy as np
from qlib import DATA, load

CUT = 0.8


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else 0.0


def slot_trade(d, start_min, hold_bars, lo, hi, direction=1):
    """Enter at the open of the bar starting `start_min` minutes after midnight UTC, exit hold_bars later."""
    t, o, sp = d["t"], d["o"], d["sp"]
    bar = int(np.median(np.diff(t)))
    idx = np.flatnonzero((t % 86400) == start_min * 60)
    idx = idx[(idx >= max(lo, 1)) & (idx + hold_bars < hi)]
    idx = idx[(t[idx + hold_bars] - t[idx]) == hold_bars * bar]
    cost = np.maximum(sp[idx], sp[idx - 1])  # conservative: the wider of the entry bar and the bar before it
    gross = direction * (o[idx + hold_bars] - o[idx])
    return t[idx], gross, cost


if __name__ == "__main__":
    cmd, syms = sys.argv[1], sys.argv[2:]
    for s in syms:
        if cmd == "presample":
            raw = json.load(open(os.path.join(DATA, f"{s}.json")))
            b = raw["tf"]["H1"]
            t = np.array(b["time"], dtype=np.int64); o = np.array(b["open"]); c = np.array(b["close"])
            m15_start = load(s, "M15")["t"][0]
            pre = t < m15_start
            hr = (t // 3600) % 24
            r = (c - o) / o * 1e4
            cells = []
            for h in (0, 1, 2, 3, 4):
                x = r[pre & (hr == h)]
                cells.append(f"{h:02d}h {x.mean():+.2f}bp t{tstat(x):+.1f}")
            yrs = 1970 + t[pre] // 31557600
            by = " ".join(f"{y}:{r[pre & (hr == 2)][yrs[hr[pre] == 2] == y].mean():+.2f}" for y in np.unique(yrs))
            print(f"{s} H1 before {np.datetime64(int(m15_start), 's').astype('datetime64[D]')} (n={int((pre & (hr == 2)).sum())} days): " + " | ".join(cells) + f" || 02h by year: {by}")
            continue
        d = load(s, "M15")
        n = len(d["c"]); hi = int(n * CUT)
        if cmd == "final":  # one-shot: the last 20%, never used above
            pip = d["meta"]["point"] * 10
            tt, g, cost = slot_trade(d, 150, 2, hi, n)
            net = (g - cost) / pip
            usd = d["meta"]["trade_tick_value"] / d["meta"]["trade_tick_size"] * d["meta"]["volume_min"] * pip
            print(f"{s} HELD-OUT buy 02:30 sell 03:00 UTC ({np.datetime64(int(tt[0]), 's').astype('datetime64[D]')} -> {np.datetime64(int(tt[-1]), 's').astype('datetime64[D]')}): "
                  f"n{len(net)} gross {g.mean() / pip:+.2f} pips, cost {cost.mean() / pip:.2f}, NET {net.mean():+.2f} pips t{tstat(net):+.1f} win {np.mean(net > 0):.0%} "
                  f"| at 0.01 lot: total ${net.sum() * usd:+.2f}, worst trade ${net.min() * usd:.2f}")
            continue
        pip = d["meta"]["point"] * 10
        if cmd == "profile":
            cells = []
            for sm in range(60, 270, 15):
                tt, g, cost = slot_trade(d, sm, 1, 0, hi)
                bp = g / d["o"][np.searchsorted(d["t"], tt)] * 1e4
                cells.append(f"{sm // 60:02d}:{sm % 60:02d} {bp.mean():+.2f}bp t{tstat(bp):+.1f} sp{np.median(cost) / d['meta']['point']:.0f}")
            print(f"{s}: " + " | ".join(cells))
        else:
            tt, g, cost = slot_trade(d, 150, 2, 0, hi)
            net = (g - cost) / pip
            yrs = 1970 + tt // 31557600
            dow = ((tt // 86400) + 4) % 7
            print(f"{s} buy 02:30 sell 03:00 UTC, first 80%: n{len(net)} gross {g.mean() / pip:+.2f} pips, cost {cost.mean() / pip:.2f}, NET {net.mean():+.2f} pips t{tstat(net):+.1f} win {np.mean(net > 0):.0%} | by year: "
                  + " ".join(f"{y}:{net[yrs == y].mean():+.2f}(n{(yrs == y).sum()})" for y in np.unique(yrs))
                  + " | by weekday(Mon..Fri): " + " ".join(f"{net[dow == k].mean():+.2f}" for k in (1, 2, 3, 4, 5)))
