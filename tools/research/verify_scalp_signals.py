import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from scalp import *
from bot.scalp import analyze_scalp
d = load_scalp("XAUUSDm", "M5"); cfg = reversion(d, z=2.0, sl_atr=2.5, adx_max=30, use_rsi2=True)
n = len(d["c"]); me = mx = ent = tot = 0; aerr = 0.0
for i in range(n - 6000, n - 1):
    lo = i + 1 - 299
    s = analyze_scalp(d["t"][lo:i + 2], d["o"][lo:i + 2], d["h"][lo:i + 2], d["l"][lo:i + 2], d["c"][lo:i + 2], (7, 17))
    want = int(cfg["entry"][i]); got = {"BUY": 1, "SELL": -1, None: 0}[s.direction]
    tot += 1; ent += want != 0; me += want != got
    mx += (bool(cfg["exit_long"][i]) != s.exit_long) or (bool(cfg["exit_short"][i]) != s.exit_short)
    aerr = max(aerr, abs(s.atr * 2.5 - cfg["stop_dist"][i]) / cfg["stop_dist"][i])
print(f"XAUUSDm M5: {tot} bars, {ent} research entries | entry mismatches {me}, exit mismatches {mx}, max stop-dist rel.err {aerr:.1e}")
