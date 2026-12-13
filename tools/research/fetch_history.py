"""Download M15/H1/H4 history for the research symbols from the MT5 bridge (read-only, but it calls
symbol_select, which leaves the symbols in Market Watch). Run it on the docker network, e.g.

    docker run --rm --network tradingbot_default -e BRIDGE_TOKEN=... -e BRIDGE_URL=http://mt5:8001 \
      -e RESEARCH_DATA=/data -v $PWD/data:/data -v $PWD/fetch_history.py:/f.py --entrypoint python tradingbot-bot /f.py

Do not run it inside the bot container: 10 symbols x 3 timeframes does not fit in its 256 MB limit.
"""
import json, os, urllib.request, time
def rpc(calls):
    t=os.environ.get("BRIDGE_TOKEN","")
    req=urllib.request.Request(os.environ.get("BRIDGE_URL","http://mt5:8001")+"/rpc",data=json.dumps({"calls":calls}).encode(),headers={"Content-Type":"application/json","X-Bridge-Token":t})
    return json.load(urllib.request.urlopen(req,timeout=120))
names=["EURUSDm","GBPUSDm","AUDJPYm","EURCADm","XAUUSDm","USDJPYm","EURJPYm","GBPJPYm","AUDUSDm","USDCADm"]
rpc([{"fn":"symbol_select","args":[n,True]} for n in names]); time.sleep(3)
TF={"M15":15,"H1":16385,"H4":16388}
out={}
for n in names:
    info=rpc([{"fn":"symbol_info","args":[n]}])["results"][0]["data"]
    out[n]={"point":info["point"],"tick_size":info["trade_tick_size"],"tick_value":info["trade_tick_value"],"vmin":info["volume_min"],"vstep":info["volume_step"],"tf":{}}
    for tf,code in TF.items():
        for cnt in (60000,40000,20000,10000):
            r=rpc([{"fn":"copy_rates_from_pos","args":[n,code,0,cnt]}])["results"][0]
            if r.get("ok") and r.get("data"): break
        else:
            print(n,tf,"none"); continue
        c=r["data"]["columns"]; out[n]["tf"][tf]={k:c[k] for k in ("time","open","high","low","close","spread")}
        print(n,tf,len(c["time"]),round((c["time"][-1]-c["time"][0])/86400/365,2),"yrs",flush=True)
    json.dump(out[n],open(os.path.join(os.environ.get("RESEARCH_DATA", "data"), "%s.json" % n),"w")); out[n]=None

