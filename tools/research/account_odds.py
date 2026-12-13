"""What are the odds? The running strategy (score entries + profit lock + reversal exit, TP 3R) at the bot's lot sizes.

    python account_odds.py

Per trade: win rate, average win and loss, and the win rate that would be needed to break even.
Per account: fresh $100 accounts started every week of the history; how many are ahead after 1 week / 1 month /
3 months, and how many fall to the bot's $20 pause level. One position per symbol, spread charged, fixed lots.
"""
import numpy as np
from qlib import load
from exit_study import run, VARIANTS, SYMS

RULE = "tp 3.0, lock 0.75/0.5 + rev 0.5/0.2"
DAY = 86400

if __name__ == "__main__":
    rows = []
    print("PER TRADE (17 months of M5; BTC 52 days)")
    for s in SYMS + ["BTCUSDm"]:
        d = load(s, "M5")
        tr, usd = run(d, **VARIANTS[RULE])
        pnl = np.array([x[1] for x in tr]) * usd
        w, l = pnl[pnl > 0], pnl[pnl <= 0]
        need = -l.mean() / (w.mean() - l.mean())
        days = (d["t"][-1] - d["t"][0]) / DAY * (1.0 if s == "BTCUSDm" else 5 / 7)
        print(f"  {s:8s} win {len(w) / len(pnl):.1%}  avg win ${w.mean():.2f}  avg loss ${l.mean():.2f}  -> needs {need:.1%} wins to break even | "
              f"expectancy ${pnl.mean():+.3f}/trade (t {pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl))):+.1f}), {len(pnl) / days:.1f} trades/day = ${pnl.sum() / days:+.2f}/day")
        if s != "BTCUSDm":
            rows += [(x[0], p) for x, p in zip(tr, pnl)]
    rows.sort()
    t = np.array([r[0] for r in rows]); p = np.array([r[1] for r in rows])
    w, l = p[p > 0], p[p <= 0]
    print(f"  FX + gold pooled: win {len(w) / len(p):.1%}, avg win ${w.mean():.2f}, avg loss ${l.mean():.2f}, needs {-l.mean() / (w.mean() - l.mean()):.1%}; expectancy ${p.mean():+.3f}/trade")
    print("\nPER ACCOUNT: fresh $100, five symbols (FX + gold), started every week")
    starts = np.arange(t[0], t[-1] - 91 * DAY, 7 * DAY)
    for label, horizon in (("1 day", 1), ("1 week", 7), ("1 month", 30), ("3 months", 91)):
        fin, paused, best = [], 0, []
        for s0 in starts:
            m = (t >= s0) & (t < s0 + horizon * DAY)
            eq = 100 + np.cumsum(p[m])
            hit = np.flatnonzero(eq <= 20)
            if len(hit):
                paused += 1
                eq = eq[: hit[0] + 1]
            fin.append(eq[-1] if len(eq) else 100.0)
        fin = np.array(fin)
        print(f"  after {label:8s}: ahead {np.mean(fin > 100):4.0%} | median ${np.median(fin):6.2f} | best ${fin.max():7.2f} worst ${fin.min():6.2f} | fell to the $20 pause level {paused / len(starts):4.0%}  ({len(starts)} start dates)")
    daily = {}
    for ti, pi in zip(t, p):
        daily.setdefault(int(ti // DAY), []).append(pi)
    dsum = np.array([sum(v) for v in daily.values()])
    print(f"  single days: {np.mean(dsum > 0):.0%} of {len(dsum)} trading days were profitable; average day ${dsum.mean():+.2f}, best ${dsum.max():+.2f}, worst ${dsum.min():+.2f}")
    k = 3
    roll = np.convolve(dsum, np.ones(k), "valid")
    print(f"  any 3 consecutive days at least +$14.78 (the live result of 9-11 Dec): {np.mean(roll >= 14.78):.1%} of {len(roll)} three-day stretches")
