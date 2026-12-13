import sys, itertools, time
from scalp import *
FX = ["EURUSDm","GBPUSDm","USDJPYm","AUDJPYm","EURCADm","EURJPYm","GBPJPYm","AUDUSDm","USDCADm"]
GOLD = ["XAUUSDm"]
fam = sys.argv[1]
grids = {
 "pullback": (pullback, dict(fast=(20,), slow=(50,), adx_min=(15,25), sl_atr=(1.0,1.5), tp_r=(1.0,1.5), max_bars=(24,))),
 "reversion": (reversion, dict(z=(2.0,2.5,3.0), sl_atr=(1.5,2.5), adx_max=(20,30), use_rsi2=(False,True))),
 "breakout": (breakout, dict(n=(12,30), k=(1.0,1.5), sl_atr=(1.0,1.5), tp_r=(1.0,2.0))),
 "burst": (burst, dict(k=(2.0,3.0), mode=("fade","follow"), sl_atr=(1.0,1.5), tp_r=(1.0,1.5))),
 "orb": (orb, dict(mins=(15,30,60), tp_r=(1.0,2.0), cap_atr=(1.5,3.0))),
}
fn, g = grids[fam]; keys = list(g); t0 = time.time()
for tf in ("M5",):
    for vals in itertools.product(*g.values()):
        kw = dict(zip(keys, vals)); line = f"{fam:9s} {tf} {str(kw):62s}"
        for name, syms in (("FX", FX), ("GOLD", GOLD)):
            seg, per = run(syms, tf, fn, **kw)
            line += f" | {name} train {fmt(seg['train'])} val {fmt(seg['val'])}"
        print(line, flush=True)
print("secs", round(time.time()-t0))
