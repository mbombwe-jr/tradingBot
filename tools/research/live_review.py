"""Review of live trades: deals from the broker + the bot's own log lines (initial SL/TP) + M1 bars for the path.

    docker logs -t tradingbot 2>&1 | grep -E "lots @|order failed|close #" > events.log
    python live_review.py data/live_review.json events.log [since-epoch]

For every closed position: result in $ and in R (R = initial stop distance), how it was closed, and its maximum
favourable excursion (MFE): the best open profit it reached before it closed.
"""
import json, re, sys, calendar, time
import numpy as np

REASON = {0: "manual", 1: "mobile", 2: "web", 3: "bot", 4: "SL", 5: "TP", 6: "stop-out"}


def load(path, log_path, since=0):
    raw = json.load(open(path))
    entries = []
    pat = re.compile(r"^(\S+)\s+\S+ \S+\s+engine\s+(\S+) (BUY|SELL) ([\d.]+) lots @ ([\d.]+) conf ([\d.]+) SL ([\d.]+) TP ([\d.]+)")
    for ln in open(log_path):
        mo = pat.match(ln)
        if mo:
            ts = calendar.timegm(time.strptime(mo.group(1)[:19], "%Y-%m-%dT%H:%M:%S"))
            entries.append(dict(t=ts, sym=mo.group(2), dir=1 if mo.group(3) == "BUY" else -1, price=float(mo.group(5)),
                                conf=float(mo.group(6)), sl=float(mo.group(7)), tp=float(mo.group(8)), used=False))
    pos = {}
    for d in raw["deals"]:
        if not d.get("symbol") or d["time"] < since:
            continue
        pos.setdefault(d["position_id"], []).append(d)
    trades = []
    for pid, ds in pos.items():
        ins = [d for d in ds if d["entry"] == 0]
        outs = [d for d in ds if d["entry"] == 1]
        if not ins or not outs:
            continue
        i, o = ins[0], outs[-1]
        sym = i["symbol"]; info = raw["info"][sym]
        direction = 1 if i["type"] == 0 else -1
        usd = info["trade_tick_value"] / info["trade_tick_size"] * i["volume"]
        pnl = sum(d["profit"] + d.get("commission", 0) + d.get("swap", 0) + d.get("fee", 0) for d in ds)
        tr = dict(sym=sym, dir=direction, t_in=i["time"], t_out=o["time"], p_in=i["price"], p_out=o["price"], vol=i["volume"], pnl=pnl,
                  reason=REASON.get(o["reason"], str(o["reason"])), usd=usd, sl=None, tp=None, conf=None, point=info["point"])
        best = None
        for e in entries:
            if not e["used"] and e["sym"] == sym and e["dir"] == direction and abs(e["t"] - i["time"]) <= 5:
                if best is None or abs(e["price"] - i["price"]) < abs(best["price"] - i["price"]):
                    best = e
        if best:
            best["used"] = True
            tr.update(sl=best["sl"], tp=best["tp"], conf=best["conf"])
        m1 = raw["m1"].get(sym)
        if m1:
            t = np.array(m1["time"]); h = np.array(m1["high"]); l = np.array(m1["low"])
            a, b = np.searchsorted(t, i["time"] - 59), np.searchsorted(t, o["time"], side="right")
            if b > a:
                hi, lo = h[a:b].max(), l[a:b].min()
                # the entry and exit minutes include prices outside the trade; clamp with the fills themselves
                fav = (hi - i["price"]) if direction == 1 else (i["price"] - lo)
                adv = (i["price"] - lo) if direction == 1 else (hi - i["price"])
                tr.update(mfe=max(fav, direction * (o["price"] - i["price"]), 0.0), mae=max(adv, 0.0))
        trades.append(tr)
    return raw, sorted(trades, key=lambda x: x["t_in"])


def stat(x):
    x = np.asarray(x, float)
    return f"n{len(x):4d} total ${x.sum():+8.2f} avg ${x.mean():+.3f} win {np.mean(x > 0):.0%}" if len(x) else "n   0"


if __name__ == "__main__":
    since = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    raw, tr = load(sys.argv[1], sys.argv[2], since)
    a = raw["account"]
    print(f"account: balance {a['balance']:.2f} equity {a['equity']:.2f} margin used {a['margin']:.2f} free {a['margin_free']:.2f}; open positions {len(raw['positions'])}")
    for p in raw["positions"]:
        print(f"  open {p['symbol']} {'BUY' if p['type'] == 0 else 'SELL'} {p['volume']} @ {p['price_open']} sl {p['sl']} tp {p['tp']} profit {p['profit']:+.2f}")
    print(f"closed trades since {time.strftime('%d %b %H:%M', time.gmtime(tr[0]['t_in']))} UTC: {stat([t['pnl'] for t in tr])}")
    for s in sorted({t["sym"] for t in tr}):
        x = [t for t in tr if t["sym"] == s]
        w = [t["pnl"] for t in x if t["pnl"] > 0]; lo = [t["pnl"] for t in x if t["pnl"] <= 0]
        print(f"  {s:8s} {stat([t['pnl'] for t in x])} | avg win ${np.mean(w) if w else 0:+.2f} avg loss ${np.mean(lo) if lo else 0:+.2f} | median hold {np.median([t['t_out'] - t['t_in'] for t in x]) / 60:.0f} min")
    print("by exit type:")
    for r in sorted({t["reason"] for t in tr}):
        print(f"  {r:8s} {stat([t['pnl'] for t in tr if t['reason'] == r])}")
    byday = {}
    for t in tr:
        byday.setdefault(time.strftime("%a %d", time.gmtime(t["t_out"])), []).append(t["pnl"])
    print("by day: " + " | ".join(f"{k}: n{len(v)} ${sum(v):+.2f}" for k, v in byday.items()))
    k = [t for t in tr if t["sl"] is not None and "mfe" in t]
    for t in k:
        t["R"] = abs(t["p_in"] - t["sl"])
        t["r_final"] = t["dir"] * (t["p_out"] - t["p_in"]) / t["R"]
        t["r_mfe"] = t["mfe"] / t["R"]
        t["r_tp"] = abs(t["tp"] - t["p_in"]) / t["R"]
    print(f"\ntrades matched to the bot's log (initial SL/TP known): {len(k)}; TP is at {np.median([t['r_tp'] for t in k]):.2f}R")
    losers = [t for t in k if t["pnl"] <= 0]; winners = [t for t in k if t["pnl"] > 0]
    print(f"  winners {len(winners)}: avg result {np.mean([t['r_final'] for t in winners]):+.2f}R, avg best point {np.mean([t['r_mfe'] for t in winners]):.2f}R; reached TP: {sum(t['reason'] == 'TP' for t in winners)}")
    print(f"  losers  {len(losers)}: avg result {np.mean([t['r_final'] for t in losers]):+.2f}R, avg best point {np.mean([t['r_mfe'] for t in losers]):.2f}R")
    for th in (0.25, 0.5, 0.75, 1.0):
        x = [t for t in losers if t["r_mfe"] >= th]
        print(f"  losers that were first at least +{th}R in profit: {len(x):3d} ({len(x) / max(len(losers), 1):.0%} of losers), they lost ${sum(t['pnl'] for t in x):+.2f} in total")
    json.dump(k, open("/tmp/live_trades.json", "w")) if False else None
