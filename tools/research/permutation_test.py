import numpy as np, itertools
from walkforward import *
import strat
CFGS={"A n30/10 s2 trend":dict(n_in=30,n_out=10,stop_mult=2.0,trend_filter=True),
      "B n20/20 s3 adx20":dict(n_in=20,n_out=20,stop_mult=3.0,trend_filter=False,adx_min=20),
      "C n20 trail4 s3":dict(n_in=20,trail=4.0,stop_mult=3.0)}
def rnd_dist(kw_exit, seeds=60, p=0.025):
    out=[]
    for sd in range(seeds):
        A,B,pos,per=run("H4",strat.random_entry,seed=100+sd,p=p,**kw_exit); out.append((A['exp'],B['exp']))
    return np.array(out)
D=rnd_dist(dict(n_out=10,stop_mult=2.0))
print(f"random control (60 seeds): train mean {D[:,0].mean():+.3f} sd {D[:,0].std():.3f} | test mean {D[:,1].mean():+.3f} sd {D[:,1].std():.3f} max {D[:,1].max():+.3f}")
for name,kw in CFGS.items():
    A,B,pos,per=run("H4",strat.donchian,**kw)
    pt=(D[:,1]>=B['exp']).mean(); pa=(D[:,0]>=A['exp']).mean()
    print(f"{name:20s} train {A['exp']:+.3f} (random-beats-it {pa:.0%}) | test {B['exp']:+.3f} n{B['n']} (random-beats-it {pt:.0%})")
    print("   test per symbol:", {s[:6]:(v[0],round(v[1],2)) for s,v in per.items()})
# per-year pooled, config A
print("per-year pooled R (config A, all symbols):")
kw=CFGS["A n30/10 s2 trend"]; byyear={}
for s in SYMS:
    d=load(s,"H4"); cfg=strat.donchian(d,**kw)
    for tr in simulate(d,cfg.pop("entry"),cfg.pop("stop_dist"),**cfg):
        byyear.setdefault(int(1970+tr[0]/31557600),[]).append(tr[2])
print({y:(len(v),round(float(np.mean(v)),3)) for y,v in sorted(byyear.items())})
