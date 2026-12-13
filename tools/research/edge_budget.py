"""The arithmetic of scalping: forecastable move vs the spread, per instrument (validation window, M5 by default).

    python edge_budget.py TF H

For each instrument: out-of-sample forecast accuracy (IC), the forecast move on a typical bar and on the most confident 1%
of bars, both as a fraction of the recorded spread, and how often the forecast exceeds one spread at all.
"""
import sys
import numpy as np
import alpha as A

if __name__ == "__main__":
    tf, h = sys.argv[1], int(sys.argv[2])
    print(f"{tf}, horizon {h} bar(s), fit on first 60%, measured on the next 20%")
    print("instrument  spread/sigma   IC(test)   forecast move / spread: median   top 1%    bars where forecast > spread")
    rows = []
    for g, syms in A.GROUPS.items():
        for s in syms:
            try:
                d, X, names, vol = A.features(s, tf, [p for p in syms if p != s])
            except FileNotFoundError:
                continue
            y = A.target(d, vol, h)
            n = len(y); a, b = int(n * 0.6), int(n * 0.8)
            fit = np.zeros(n, bool); fit[300:a - h - 2] = True; fit &= np.isfinite(y)
            yc = np.clip(y, -A.CLIP, A.CLIP)
            m = A.ridge(X[fit], yc[fit], 0.02)
            pred = A.predict(m, X)
            tv = np.zeros(n, bool); tv[a:b] = True; tv &= np.isfinite(y)
            ic = np.corrcoef(pred[tv], yc[tv])[0, 1]
            sigma = d["c"] * vol * np.sqrt(h)
            ratio = np.abs(pred * sigma)[tv] / d["sp"][tv]
            rows.append((np.median(d["sp"][tv] / sigma[tv]), s, ic, np.median(ratio), np.percentile(ratio, 99), np.mean(ratio > 1)))
    for cost, s, ic, med, top, frac in sorted(rows):
        print(f"{s:10s}  {cost:8.2f}     {ic:+.4f}        {med:14.2f}   {top:8.2f}        {frac:8.2%}")
