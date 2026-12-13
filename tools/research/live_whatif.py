"""Replay the bot's real trades on M1 bars with different exit rules (same entries, so the comparison is paired).

    python live_whatif.py data/live_review.json events.log [since-epoch]

'current' re-simulates the bot's own exits (initial SL/TP + 2 ATR trailing) as a check of the replay itself.
"""
import sys
import numpy as np
from live_review import load
from exit_study import score_of

RULES = {
    "current exits (replayed)": dict(tp="log", trail=2.0),
    "break-even at +0.5R": dict(tp="log", trail=2.0, be=0.5),
    "lock 0.5/0.5 + reversal exit, TP 3R": dict(tp=3.0, trail=2.0, lock=(0.5, 0.5), rev=(0.5, 0.2)),
    "lock 0.75/0.5 + reversal exit, TP 3R": dict(tp=3.0, trail=2.0, lock=(0.75, 0.5), rev=(0.5, 0.2)),
    "lock 0.5/0.5 only, TP 3R": dict(tp=3.0, trail=2.0, lock=(0.5, 0.5)),
}


def m5_of(sym, m1):
    t = np.array(m1["time"]); b = t // 300
    idx = np.flatnonzero(np.diff(b, prepend=b[0] - 1))
    o = np.array(m1["open"])[idx]; c = np.array(m1["close"])[np.append(idx[1:] - 1, len(t) - 1)]
    h = np.maximum.reduceat(np.array(m1["high"]), idx); l = np.minimum.reduceat(np.array(m1["low"]), idx)
    d = dict(sym="live-" + sym, tf="M5", o=o, h=h, l=l, c=c, t=b[idx] * 300)
    score, atr = score_of(d)
    return d["t"], score, atr


def replay(tr, m1, m5, point, tp, trail=2.0, be=None, lock=None, rev=None):
    t = m1["t"]; o, h, l, c, sp = m1["o"], m1["h"], m1["l"], m1["c"], m1["sp"]
    t5, score, atr5 = m5
    dr, e, R = tr["dir"], tr["p_in"], tr["R"]
    sl = tr["sl"]
    tpx = tr["tp"] if tp == "log" else e + dr * tp * R
    mfe = 0.0
    j0 = np.searchsorted(t, tr["t_in"], side="right")
    for j in range(j0, len(t)):
        s = sp[j]
        if dr == 1:
            if l[j] <= sl:
                return min(sl, o[j]), mfe
            if h[j] >= tpx:
                return tpx, mfe
            best, now = h[j], c[j]
        else:
            if h[j] + s >= sl:
                return max(sl, o[j] + s), mfe
            if l[j] + s <= tpx:
                return tpx, mfe
            best, now = l[j] + s, c[j] + s
        mfe = max(mfe, dr * (best - e))
        k = np.searchsorted(t5, t[j] + 60 - 300, side="right") - 1  # last M5 bar that is closed after this minute
        a = atr5[k] if k >= 0 and np.isfinite(atr5[k]) else R / 1.5
        cands = [best - dr * max(a * trail, 80 * point)] if trail else []
        if be is not None and mfe >= be * R:
            cands.append(e + dr * s)
        if lock is not None and mfe >= lock[0] * R:
            cands.append(e + dr * (mfe - lock[1] * R))
        for cand in cands:
            sl = max(sl, cand) if dr == 1 else min(sl, cand)
        sl = min(sl, now) if dr == 1 else max(sl, now)
        if rev is not None and (t[j] + 60) % 300 == 0 and k >= 60 and t5[k] == t[j] + 60 - 300 and mfe >= rev[0] * R and dr * score[k] <= rev[1] and j + 1 < len(t):
            return o[j + 1] + (sp[j + 1] if dr == -1 else 0.0), mfe
        if tr["reason"] == "bot" and t[j] + 60 > tr["t_out"]:
            return tr["p_out"], mfe  # the bot closed it on an opposite signal; keep that
    return now, mfe


if __name__ == "__main__":
    since = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    raw, trades = load(sys.argv[1], sys.argv[2], since)
    trades = [t for t in trades if t["sl"] is not None]
    for t in trades:
        t["R"] = abs(t["p_in"] - t["sl"])
    data = {}
    for s, m in raw["m1"].items():
        pt = raw["info"][s]["point"]
        data[s] = (dict(t=np.array(m["time"]), o=np.array(m["open"]), h=np.array(m["high"]), l=np.array(m["low"]), c=np.array(m["close"]),
                        sp=np.array(m["spread"], float) * pt), m5_of(s, m), pt)
    actual = np.array([t["pnl"] for t in trades])
    print(f"{len(trades)} real trades, actual result ${actual.sum():+.2f} (win {np.mean(actual > 0):.0%})")
    base = None
    for name, rule in RULES.items():
        res, turned = [], 0
        for t in trades:
            m1, m5, pt = data[t["sym"]]
            px, mfe = replay(t, m1, m5, pt, **rule)
            pnl = t["dir"] * (px - t["p_in"]) * t["usd"]
            res.append(pnl)
            turned += (mfe >= 0.5 * t["R"]) and pnl < 0
        res = np.array(res)
        if base is None:
            base = res
            extra = f"(replay vs actual per-trade correlation {np.corrcoef(res, actual)[0, 1]:.2f})"
        else:
            dlt = res - base
            extra = f"vs current: ${dlt.sum():+7.2f} total, ${dlt.mean():+.3f}/trade (paired t {dlt.mean() / (dlt.std(ddof=1) / np.sqrt(len(dlt))):+.1f}); better on {np.mean(dlt > 0.005):.0%}, worse on {np.mean(dlt < -0.005):.0%} of trades"
        per = " ".join(f"{s[:6]} {res[[t['sym'] == s for t in trades]].sum():+.1f}" for s in sorted({t['sym'] for t in trades}))
        print(f"  {name:38s} total ${res.sum():+8.2f} win {np.mean(res > 0):.0%} avg win ${res[res > 0].mean():.2f} avg loss ${res[res <= 0].mean():.2f} | profit-then-loss trades {turned:3d} | {extra}")
        print(f"  {'':38s} by symbol: {per}")
