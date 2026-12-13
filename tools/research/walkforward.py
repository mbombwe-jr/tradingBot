import sys, itertools, time, numpy as np
from lib import *
import strat
SYMS=["EURUSDm","GBPUSDm","AUDJPYm","EURCADm","XAUUSDm","USDJPYm","EURJPYm","GBPJPYm","AUDUSDm","USDCADm"]
def run(tf, fn, **kw):
    tr_all=[];te_all=[];pos=0;per={}
    for s in SYMS:
        d=load(s,tf); cut=split_time(d,0.6)
        cfg=fn(d,**kw)
        trs=simulate(d, cfg.pop("entry"), cfg.pop("stop_dist"), **cfg)
        a=[x[2] for x in trs if x[0]<cut]; b=[x[2] for x in trs if x[0]>=cut]
        tr_all+=a; te_all+=b; per[s]=(len(b), np.mean(b) if b else 0)
        pos+= (np.mean(b)>0) if b else 0
    A,B=stats(tr_all),stats(te_all)
    return A,B,pos,per
def show(name,tf,kw,r):
    A,B,pos,per=r
    print(f"{name:10s} {tf:3s} {str(kw):55s} train n{A['n']:5d} exp{A['exp']:+.3f} | TEST n{B['n']:5d} exp{B['exp']:+.3f} t{B['t']:+.1f} win{B['win']:.0%} PF{B['pf']:.2f} pos{pos}/10",flush=True)
if __name__=="__main__":
    which=sys.argv[1]
    t0=time.time()
    if which=="base":
        for tf in ("M15","H1","H4"):
            for thr in (0.6,0.7,0.8):
                show("baseline",tf,{"thr":thr},run(tf,strat.baseline,thr=thr))
    if which=="donch":
        for tf in ("H1","H4"):
            for ni,no,sm in itertools.product((20,55,100),(10,20),(2.0,3.0)):
                kw=dict(n_in=ni,n_out=no,stop_mult=sm); show("donchian",tf,kw,run(tf,strat.donchian,**kw))
    if which=="pull":
        for tf in ("H1","H4"):
            for th,sm,mb in itertools.product((10,20,30),(2.0,3.0),(8,16)):
                kw=dict(rsi_th=th,stop_mult=sm,max_bars=mb); show("pullback",tf,kw,run(tf,strat.pullback,**kw))
    if which=="boll":
        for tf in ("H1","H4"):
            for k,am,sm in itertools.product((2.0,2.5),(18,25),(2.0,3.0)):
                kw=dict(k=k,adx_max=am,stop_mult=sm); show("bollrev",tf,kw,run(tf,strat.bollinger_rev,**kw))
    if which=="lon":
        for rr,w in itertools.product((1.5,2.0,3.0),((7,10),(7,12))):
            kw=dict(rr=rr,window=w); show("london","M15",kw,run("M15",strat.london_break,**kw))
    print("secs",round(time.time()-t0))
