"""Fetch bars from the MT5 bridge into compressed <data>/<symbol>_<TF>.npz (paged, because the terminal
serves at most 100,000 bars per timeframe and large single requests fail).

    python fetch_npz.py M5 100000 EURUSDm GBPUSDm ...      # run on the docker network, see fetch_history.py

Read-only apart from symbol_select (adds the symbols to Market Watch). The bar `spread` field is the MINIMUM
spread seen in the bar, so it understates the real cost; see cost_model.py for the live calibration.
"""
import json, os, sys, time, urllib.request
import numpy as np

TF = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 16385, "H4": 16388}
DATA = os.environ.get("RESEARCH_DATA", "data")
CHUNK = 25000


def rpc(calls, timeout=180):
    req = urllib.request.Request(os.environ.get("BRIDGE_URL", "http://mt5:8001") + "/rpc", data=json.dumps({"calls": calls}).encode(),
                                 headers={"Content-Type": "application/json", "X-Bridge-Token": os.environ.get("BRIDGE_TOKEN", "")})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def fetch(sym, tf, want):
    parts, pos = [], 0
    while pos < want:
        cols = None
        for attempt in range(4):
            r = rpc([{"fn": "copy_rates_from_pos", "args": [sym, TF[tf], pos, min(CHUNK, want - pos)]}])["results"][0]
            if r.get("ok") and r.get("data") and r["data"]["columns"]["time"]:
                cols = r["data"]["columns"]
                break
            time.sleep(4)  # the terminal may still be downloading this symbol's history
        if cols is None:
            break
        parts.append(cols)
        pos += len(cols["time"])
        if len(cols["time"]) < min(CHUNK, want - (pos - len(cols["time"]))):
            break
    if not parts:
        return None
    keys = ("time", "open", "high", "low", "close", "spread", "tick_volume")
    out = {k: np.concatenate([np.asarray(p[k]) for p in reversed(parts)]) for k in keys}  # oldest first
    order = np.argsort(out["time"], kind="stable")
    return {k: v[order] for k, v in out.items()}


if __name__ == "__main__":
    tf, want, syms = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rpc([{"fn": "symbol_select", "args": [s, True]} for s in syms])
    time.sleep(3)
    for s in syms:
        info = rpc([{"fn": "symbol_info", "args": [s]}])["results"][0].get("data")
        if not info:
            print(s, "unavailable", flush=True)
            continue
        d = fetch(s, tf, want)
        if d is None:
            print(s, tf, "no data", flush=True)
            continue
        meta = {k: info[k] for k in ("point", "digits", "trade_tick_size", "trade_tick_value", "volume_min", "volume_step",
                                     "trade_contract_size", "currency_profit", "trade_stops_level")}
        np.savez_compressed(os.path.join(DATA, f"{s}_{tf}.npz"), meta=json.dumps(meta), **d)
        print(s, tf, len(d["time"]), "bars", time.strftime("%Y-%m-%d", time.gmtime(int(d["time"][0]))), "->",
              time.strftime("%Y-%m-%d", time.gmtime(int(d["time"][-1]))), flush=True)
