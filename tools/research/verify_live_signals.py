import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lib import load
import strat
from bot.trend import analyze_trend
for sym in ("XAUUSDm","EURUSDm","GBPJPYm"):
    d=load(sym,"H4"); cfg=strat.donchian(d,n_in=30,n_out=10,stop_mult=2.0,trend_filter=True)
    n=len(d["c"]); mism_e=mism_x=tot=ent=0; atr_err=[]
    for i in range(n-1500,n-1,1):
        lo=i+1-599
        o,h,l,c=(d[k][lo:i+2] for k in ("o","h","l","c"))
        # window = 599 closed bars ending at i, plus bar i+1 standing in for the forming bar
        s=analyze_trend(o,h,l,c,30,10)
        want=int(cfg["entry"][i]); got={"BUY":1,"SELL":-1,None:0}[s.direction]
        tot+=1; ent+=want!=0
        mism_e+= want!=got
        mism_x+= (bool(cfg["exit_long"][i])!=s.exit_long) or (bool(cfg["exit_short"][i])!=s.exit_short)
        atr_err.append(abs(s.atr-cfg["stop_dist"][i]/2.0)/(cfg["stop_dist"][i]/2.0))
    print(f"{sym}: {tot} bars, {ent} research entries | entry mismatches {mism_e}, exit mismatches {mism_x}, max ATR rel.err {max(atr_err):.2e}")
