"""Gold M5 mean-reversion scalper on a $100 account: which stop keeps the validated rule tradable at the 0.01 minimum lot?

    python gold_scalp_sizing.py            design (first 60%) and validation (next 20%)
    FINAL=1 python gold_scalp_sizing.py CAP FLOOR   one-shot on the last 20% for the chosen risk-capped stop
    python gold_scalp_sizing.py account    a $100 account run the way the bot sizes it (cap = 5% of the CURRENT balance)

Entry / exit rules are the ones in bot/scalp.py (z=2 Bollinger fade, RSI(2) extreme, ADX<30, 07-17 UTC, exit at the mean
or after 15 bars). Only the stop changes:
  atr X    : stop = X * ATR (2.5 is the originally tested value; a 0.01 lot then risks about $12 of $100)
  cap C/F  : stop = min(2.5 * ATR, $C); the trade is skipped when $C is less than F * ATR (too tight to be a real stop)
All money figures are for one 0.01 lot ($1 per $1 move in gold), spread charged on every trade.
"""
import os, sys
import numpy as np
from qlib import load, usd_per_price_unit
from lib import simulate
import scalp as S

KW = dict(z=2.0, sl_atr=2.5, adx_max=30, use_rsi2=True)


def trades(d, mode, x, floor=0.0):
    cfg = S.reversion(d, **KW)
    atr = S.I(d)["atr"]
    entry = cfg.pop("entry").copy()
    cfg.pop("stop_dist")
    if mode == "atr":
        stop = atr * x
    else:
        stop = np.minimum(2.5 * atr, x)
        entry[~(x >= floor * atr)] = 0
    return simulate(d, entry, stop, max_spread_frac=0.10, **cfg)


def report(tr, lo, hi, usd):
    sel = [t for t in tr if lo <= t[0] < hi]
    if len(sel) < 20:
        return f"n{len(sel):4d}  -"
    pnl = np.array([t[2] * t[3] for t in sel]) * usd
    risk = np.array([t[3] for t in sel]) * usd
    eq = np.cumsum(pnl)
    dd = np.max(np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:] - eq)
    tstat = pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl)))
    days = (hi - lo) / 86400 * 5 / 7
    return (f"n{len(sel):4d} ({len(sel) / days:.1f}/day) ${pnl.mean():+.3f}/trade t{tstat:+.1f} win {np.mean(pnl > 0):.0%} | total ${pnl.sum():+7.2f} "
            f"maxDD ${dd:5.2f} | stop: median ${np.median(risk):.2f} worst loss ${pnl.min():.2f}")


def account_run(d, lo, hi, balance=100.0, cap_frac=0.05, floor=1.0, min_balance=20.0, max_bars=15, gate=0.10):
    """Sequential simulation with the bot's sizing: stop = min(2.5 ATR, cap_frac x balance at the minimum lot),
    skipped when that is tighter than floor x ATR. Returns (final balance, trades, lowest balance, skipped signals)."""
    cfg = S.reversion(d, **KW)
    entry, xl, xs, atr = cfg["entry"], cfg["exit_long"], cfg["exit_short"], S.I(d)["atr"]
    o, h, l, sp = d["o"], d["h"], d["l"], d["sp"]
    usd = usd_per_price_unit(d)
    pos, n_tr, low, skipped = None, 0, balance, 0
    for i in range(max(lo, 250), hi - 1):
        if pos:
            dr, e, sl, bars, spr = pos
            pos[3] = bars = bars + 1
            hit = None
            if dr == 1 and l[i] <= sl:
                hit = sl if o[i] > sl else o[i]
            elif dr == -1 and h[i] >= sl:
                hit = sl if o[i] < sl else o[i]
            if hit is None and (bars >= max_bars or (dr == 1 and xl[i]) or (dr == -1 and xs[i])):
                hit = o[i + 1]
            if hit is not None:
                balance += (dr * (hit - e) - spr) * usd
                low = min(low, balance)
                n_tr += 1
                pos = None
        if pos is None and entry[i] != 0 and np.isfinite(atr[i]):
            cap = cap_frac * balance / usd
            if balance < min_balance or cap < floor * atr[i]:
                skipped += 1
                continue
            stop = min(2.5 * atr[i], cap)
            if sp[i + 1] > gate * stop:
                continue
            pos = [entry[i], o[i + 1], o[i + 1] - entry[i] * stop, 0, sp[i + 1]]
    return balance, n_tr, low, skipped


if __name__ == "__main__":
    d = load("XAUUSDm", "M5")
    usd = usd_per_price_unit(d)
    t = d["t"]; n = len(t)
    a, b = t[int(n * 0.6)], t[int(n * 0.8)]
    if len(sys.argv) > 1 and sys.argv[1] == "account":
        full = account_run(d, 0, n)
        print(f"$100 account, bot sizing (cap 5% of current balance, floor 1.0 ATR), whole history ({n} bars, ~{(t[-1] - t[0]) / 86400 / 30.4:.0f} months): "
              f"final ${full[0]:.2f}, {full[1]} trades, lowest ${full[2]:.2f}, {full[3]} signals skipped by the cap")
        win = 17000  # about three months of M5 bars
        res = np.array([account_run(d, s0, s0 + win) for s0 in range(0, n - win, 2500)])
        fin, low = res[:, 0], res[:, 2]
        print(f"fresh $100 accounts, {len(res)} start dates, ~3 months each: final median ${np.median(fin):.0f}, worst ${fin.min():.0f}, best ${fin.max():.0f}; "
              f"ended above $100: {np.mean(fin > 100):.0%}; ended below $70: {np.mean(fin < 70):.0%}; lowest point median ${np.median(low):.0f}, worst ${low.min():.0f}; trades median {np.median(res[:, 1]):.0f}")
        for cf in (0.03, 0.08):
            r2 = np.array([account_run(d, s0, s0 + win, cap_frac=cf) for s0 in range(0, n - win, 2500)])
            print(f"  for comparison cap {cf:.0%}: final median ${np.median(r2[:, 0]):.0f}, worst ${r2[:, 0].min():.0f}, best ${r2[:, 0].max():.0f}, trades median {np.median(r2[:, 1]):.0f}")
        sys.exit()
    if os.environ.get("FINAL") == "1":
        cap, floor = float(sys.argv[1]), float(sys.argv[2])
        print(f"HELD-OUT last 20% ({np.datetime64(int(b), 's').astype('datetime64[D]')} -> {np.datetime64(int(t[-1]), 's').astype('datetime64[D]')}), 0.01 lot")
        print(f"  cap ${cap:g} floor {floor}xATR : {report(trades(d, 'cap', cap, floor), b, t[-1] + 1, usd)}")
        print(f"  atr 2.5 (reference)  : {report(trades(d, 'atr', 2.5), b, t[-1] + 1, usd)}")
        for mult in (1.5, 2.0):
            dd = dict(d); dd["sp"] = d["sp"] * mult
            print(f"  cap ${cap:g}, spread x{mult} : {report(trades(dd, 'cap', cap, floor), b, t[-1] + 1, usd)}")
        sys.exit()
    print(f"XAUUSD M5, {n} bars, ATR(M5) median ${np.nanmedian(S.I(d)['atr']):.2f}; design = first 60%, validation = next 20%")
    variants = [("atr", 2.5, 0), ("atr", 1.5, 0), ("atr", 1.0, 0)] + [("cap", c, f) for c in (4.0, 5.0, 6.0) for f in (0.6, 0.8, 1.0)]
    for mode, x, f in variants:
        tr = trades(d, mode, x, f)
        name = f"atr {x}" if mode == "atr" else f"cap ${x:g} floor {f}"
        print(f"{name:18s} design {report(tr, t[0], a, usd)}")
        print(f"{'':18s} valid. {report(tr, a, b, usd)}")
