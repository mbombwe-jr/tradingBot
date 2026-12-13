"""Quick offline check of the strategy on bar data dumped from the bridge.

    curl -s -X POST http://mt5:8001/rpc \\
      -d '{"calls":[{"fn":"copy_rates_from_pos","args":["EURUSD",5,0,20000]}]}' > rates.json
    python tools/backtest.py rates.json --pips 0.0001 --spread 1.2 --thresholds 0.5,0.6,0.7,0.8

Simplified model: one position per symbol, entries at the next bar's open, SL checked before TP
inside a bar, spread charged once per round trip. It is a sanity check for signal frequency and
edge, not a profit forecast.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bot.strategy import analyze  # noqa: E402


def compute_signals(cols, window=300):
    o, h, l, c = (np.array(cols[k], dtype=float) for k in ("open", "high", "low", "close"))
    n = len(c)
    direction = np.zeros(n, dtype=int)
    confidence = np.zeros(n)
    atr = np.zeros(n)
    for i in range(window, n - 1):
        s = analyze(o[i - window + 1:i + 1], h[i - window + 1:i + 1], l[i - window + 1:i + 1], c[i - window + 1:i + 1])
        if s and s.direction:
            direction[i] = 1 if s.direction == "BUY" else -1
            confidence[i] = s.confidence
            atr[i] = s.atr
    return (o, h, l, c), (direction, confidence, atr)


def simulate(bars, sigs, pip, spread_pips, threshold, sl_mult, rr, min_sl_pips, reverse, start=300):
    o, h, l, c = bars
    direction, confidence, atr = sigs
    trades, pos = [], None

    def close_pos(price):
        d, entry = pos[0], pos[1]
        trades.append(d * (price - entry) / pip - spread_pips)

    for i in range(start, len(c) - 1):
        if pos:
            d, entry, sl, tp = pos
            if d == 1:
                hit = sl if l[i] <= sl else tp if h[i] >= tp else None
            else:
                hit = sl if h[i] >= sl else tp if l[i] <= tp else None
            if hit is not None:
                close_pos(hit)
                pos = None
        d = direction[i]
        if d == 0 or confidence[i] < threshold or (pos and (pos[0] == d or not reverse)):
            continue
        if pos:
            close_pos(o[i + 1])
        sl_dist = max(atr[i] * sl_mult, min_sl_pips * pip)
        entry = o[i + 1]
        pos = (d, entry, entry - d * sl_dist, entry + d * sl_dist * rr)
    return np.array(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--pips", default="0.0001", help="pip size per series, comma separated")
    ap.add_argument("--spread", type=float, default=1.2, help="pips")
    ap.add_argument("--thresholds", default="0.5,0.6,0.7,0.8")
    ap.add_argument("--sl-mult", type=float, default=1.5)
    ap.add_argument("--rr", type=float, default=1.5)
    ap.add_argument("--min-sl-pips", type=float, default=8)
    ap.add_argument("--no-reverse", action="store_true")
    args = ap.parse_args()

    pips = [float(p) for p in args.pips.split(",")]
    data = json.load(open(args.file))
    for idx, res in enumerate(data["results"]):
        cols = res["data"]["columns"]
        pip = pips[idx] if idx < len(pips) else pips[-1]
        bars, sigs = compute_signals(cols)
        days = (cols["time"][-1] - cols["time"][0]) / 86400
        for th in (float(t) for t in args.thresholds.split(",")):
            t = simulate(bars, sigs, pip, args.spread, th, args.sl_mult, args.rr, args.min_sl_pips, not args.no_reverse)
            print(f"series {idx} thr {th}: {len(t)} trades ({len(t) / max(days, 1):.1f}/day) "
                  f"win-rate {(t > 0).sum() / max(len(t), 1):.0%} net {t.sum():.0f} pips")


if __name__ == "__main__":
    main()
