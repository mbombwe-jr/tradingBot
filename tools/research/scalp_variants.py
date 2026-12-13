import sys, itertools, time
from scalp import *
FX = ["EURUSDm","GBPUSDm","USDJPYm","AUDJPYm","EURCADm","EURJPYm","GBPJPYm","AUDUSDm","USDCADm"]
GOLD = ["XAUUSDm"]
fam, tf = sys.argv[1], sys.argv[2]
grids = {
 "pullback": (pullback, dict(adx_min=(20,), sl_atr=(1.5,), tp_r=(1.0,1.5), htf=(0,600), gate=(0.25,0.10))),
 "breakout": (breakout, dict(n=(20,), k=(1.2,), sl_atr=(1.0,), tp_r=(1.0,2.0), htf=(0,600), gate=(0.25,0.10))),
 "reversion": (reversion, dict(z=(2.0,2.5), sl_atr=(2.5,), adx_max=(30,), use_rsi2=(False,True), gate=(0.10,))),
 "burst": (burst, dict(k=(2.0,3.0), mode=("fade","follow"), sl_atr=(1.5,), tp_r=(1.0,), gate=(0.25,))),
 "orb": (orb, dict(mins=(30,), tp_r=(1.0,2.0), cap_atr=(1.5,3.0))),
}
fn, g = grids[fam]; keys = list(g); groups = (("GOLD", GOLD),) if tf == "M1" else (("FX", FX), ("GOLD", GOLD))
for vals in itertools.product(*g.values()):
    kw = dict(zip(keys, vals)); line = f"{fam:9s} {tf} {str(kw):70s}"
    for name, syms in groups:
        seg, per = run(syms, tf, fn, **dict(kw))
        line += f" | {name} train {fmt(seg['train'])} val {fmt(seg['val'])}"
    print(line, flush=True)
print("secs")
