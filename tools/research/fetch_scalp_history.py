"""Download M1 (6 symbols, 80k bars ~ 78 days) and M5 (10 symbols, 80k bars ~ 1 year) history from the bridge.
See fetch_history.py for how to run it on the docker network; the broker caps history at 80,000 bars per request here.
Leaves the symbols selected in Market Watch."""
import json, os, urllib.request, time, sys
def rpc(calls):
    req=urllib.request.Request(os.environ.get("BRIDGE_URL","http://mt5:8001")+"/rpc",data=json.dumps({"calls":calls}).encode(),headers={"Content-Type":"application/json","X-Bridge-Token":os.environ.get("BRIDGE_TOKEN","")})
    return json.load(urllib.request.urlopen(req,timeout=180))
M1=["EURUSDm","GBPUSDm","USDJPYm","AUDJPYm","EURCADm","XAUUSDm"]
M5=M1+["EURJPYm","GBPJPYm","AUDUSDm","USDCADm"]
rpc([{"fn":"symbol_select","args":[n,True]} for n in M5]); time.sleep(3)
for n in M5:
    info=rpc([{"fn":"symbol_info","args":[n]}])["results"][0]["data"]
    out={"point":info["point"],"tick_size":info["trade_tick_size"],"tick_value":info["trade_tick_value"],"vmin":info["volume_min"],"vstep":info["volume_step"],"tf":{}}
    for tf,code,syms,counts in (("M1",1,M1,(400000,250000,150000,80000)),("M5",5,M5,(120000,80000,40000))):
        if n not in syms: continue
        for cnt in counts:
            try:
                r=rpc([{"fn":"copy_rates_from_pos","args":[n,code,0,cnt]}])["results"][0]
            except Exception as e:
                print(n,tf,cnt,"error",e,flush=True); continue
            if r.get("ok") and r.get("data"): break
        else:
            print(n,tf,"none",flush=True); continue
        c=r["data"]["columns"]; out["tf"][tf]={k:c[k] for k in ("time","open","high","low","close","spread","tick_volume")}
        print(n,tf,len(c["time"]),round((c["time"][-1]-c["time"][0])/86400),"days",flush=True)
        del r,c
    json.dump(out,open(os.path.join(os.environ.get("RESEARCH_DATA", "data"), "%s_scalp.json" % n),"w")); del out
