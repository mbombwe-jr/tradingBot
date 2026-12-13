"""Loader + small numeric helpers for the npz bar files written by fetch_npz.py."""
import json, os
import numpy as np

DATA = os.environ.get("RESEARCH_DATA", "data")
_cache = {}


def load(sym, tf, spread_mult=1.0):
    key = (sym, tf)
    if key not in _cache:
        z = np.load(os.path.join(DATA, f"{sym}_{tf}.npz"))
        meta = json.loads(str(z["meta"]))
        d = {k: z[k].astype(np.int64 if k == "time" else float) for k in ("time", "open", "high", "low", "close", "spread", "tick_volume")}
        sp = d["spread"]
        nz = sp[sp > 0]
        fill = np.median(nz[-5000:]) if len(nz) else 0.0
        d["sp"] = np.where(sp > 0, sp, fill) * meta["point"]  # recorded (minimum) spread in price units
        d.update(sym=sym, tf=tf, meta=meta, t=d["time"], o=d["open"], h=d["high"], l=d["low"], c=d["close"])
        _cache[key] = d
    d = _cache[key]
    if spread_mult != 1.0:
        d = dict(d)
        d["sp"] = d["sp"] * spread_mult
    return d


def true_range(d):
    pc = np.concatenate(([d["c"][0]], d["c"][:-1]))
    return np.maximum.reduce([d["h"] - d["l"], np.abs(d["h"] - pc), np.abs(d["l"] - pc)])


def usd_per_price_unit(d, lots=None):
    """Account-currency value of a 1.0 price move for `lots` (default: the minimum lot)."""
    m = d["meta"]
    lots = m["volume_min"] if lots is None else lots
    return m["trade_tick_value"] / m["trade_tick_size"] * lots
