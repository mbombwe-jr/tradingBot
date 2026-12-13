import numpy as np
from walkforward import *
import strat
SET=["EURUSDm","GBPUSDm","AUDJPYm","EURCADm","XAUUSDm"]
def mk(tf,fn,**kw):
    tr={};sp={}
    for s in SET:
        d=load(s,tf); cfg=fn(d,**kw); tr[s]=simulate(d,cfg.pop("entry"),cfg.pop("stop_dist"),**cfg)
        sp[s]=dict(tick_size=d["tick_size"],tick_value=d["tick_value"],vmin=d["vmin"],vstep=d["vstep"])
    return tr,sp
YR=31557600; MON=YR/12
def windows(tr,sp,rf,cap,label,months=12,min_start=None):
    ts=[x[0] for v in tr.values() for x in v]; t1=max(ts); t0=max(min(x[0] for x in v) for v in TR_REF.values())
    res=[]; t=t0
    while t+months*MON<=t1:
        r=portfolio(tr,sp,100.0,rf,cap,6,t_from=t,t_to=t+months*MON); res.append(r); t+=MON
    f=np.array([r["final"] for r in res]); dd=np.array([r["maxdd"] for r in res]); tk=np.array([r["taken"] for r in res])
    print(f"{label:34s} windows {len(res):3d} | median final ${np.median(f):6.0f} p10 ${np.percentile(f,10):5.0f} p90 ${np.percentile(f,90):6.0f} | >$100: {(f>100).mean():.0%} <$50: {(f<50).mean():.0%} | median maxDD {np.median(dd):.0%} worst {dd.max():.0%} | trades/yr {np.median(tk):.0f}")
TR_REF=None
tr,sp=mk("H4",strat.donchian,n_in=30,n_out=10,stop_mult=2.0,trend_filter=True)
TR_REF={k:v for k,v in tr.items() if k!='XAUUSDm'}
print("NEW: H4 trend breakout, 12-month fresh $100 accounts (risk 1%/trade, per-trade min-lot cap varies)")
for cap in (0.04,0.05,0.07,0.10,0.15):
    windows(tr,sp,0.01,cap,f"  cap {cap:.0%}")
windows(tr,sp,0.02,0.07,"  risk 2%, cap 7%")
trs={k:v for k,v in tr.items() if k!="XAUUSDm"}
windows(trs,sp,0.01,0.07,"  cap 7%, no gold")
print("OLD: score strategy, same sizing rules (generous: it would really floor at 0.02 lot)")
for tf in ("H1","M15"):
    tb,sb=mk(tf,strat.baseline,thr=0.7); TR_REF={k:v for k,v in tb.items() if k!='XAUUSDm'}
    windows(tb,sb,0.01,0.07,f"  {tf} thr0.7 cap 7%")
