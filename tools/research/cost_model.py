"""Rank instruments by how expensive they are to scalp: recorded spread vs the size of an M5 bar.

    python cost_model.py rank              # table for every *_M5.npz in the data folder
    python cost_model.py live FILE.json    # calibrate the recorded (minimum) bar spread against sampled live quotes
"""
import glob, json, os, sys
import numpy as np
from qlib import DATA, load, true_range, usd_per_price_unit


def rank():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*_M5.npz"))):
        s = os.path.basename(f)[:-7]
        d = load(s, "M5")
        tr = true_range(d)[-20000:]
        sp = d["sp"][-20000:]
        t = d["t"][-20000:]
        hr = (t // 3600) % 24
        atr = tr.mean()
        ratio = np.median(sp) / atr
        by_hr = [np.median(sp[hr == h]) / tr[hr == h].mean() if (hr == h).sum() > 50 else np.nan for h in range(24)]
        usd = usd_per_price_unit(d)
        rows.append((ratio, s, np.median(sp), atr, np.nanmin(by_hr), int(np.nanargmin(by_hr)), np.nanmax(by_hr), int(np.nanargmax(by_hr)),
                     np.median(sp) * usd, 2.5 * atr * usd, d["meta"]["volume_min"]))
    print("symbol    spread/ATR(M5)  best hour      worst hour     | at min lot: spread cost  2.5xATR stop = % of $100")
    for r in sorted(rows):
        print(f"{r[1]:9s} {r[0]:8.3f}      {r[4]:.3f} @{r[5]:02d}h    {r[6]:.2f} @{r[7]:02d}h   | lot {r[10]:<5g} ${r[8]:6.3f}      ${r[9]:7.2f} = {r[9]:5.1f}%")
    return rows


def live(path):
    raw = json.load(open(path))
    print("symbol     n   live spread: median / mean / p90 (points) | recorded bar spread (min) | live median / recorded")
    out = {}
    for s, ticks in raw.items():
        if len(ticks) < 60:
            continue
        a = np.array(ticks, dtype=float)
        try:
            d = load(s, "M1")
        except FileNotFoundError:
            continue
        pt = d["meta"]["point"]
        live_sp = (a[:, 3] - a[:, 2]) / pt
        mins = (a[:, 0] // 60 * 60).astype(np.int64)
        idx = {int(t): i for i, t in enumerate(d["t"])}
        rec, liv = [], []
        for m in np.unique(mins):
            if int(m) in idx and (mins == m).sum() >= 20:
                rec.append(d["spread"][idx[int(m)]])
                liv.append(np.median(live_sp[mins == m]))
        if len(rec) < 5:
            continue
        rec, liv = np.array(rec), np.array(liv)
        ratio = np.median(liv) / max(np.median(rec), 1e-9)
        out[s] = ratio
        print(f"{s:9s} {len(live_sp):5d}   {np.median(live_sp):7.1f} / {live_sp.mean():7.1f} / {np.percentile(live_sp, 90):7.1f}        | {np.median(rec):7.1f}  | {ratio:5.2f}x  ({len(rec)} minutes)")
    if out:
        v = np.array(list(out.values()))
        print(f"median ratio over {len(v)} symbols: {np.median(v):.2f}x  (range {v.min():.2f}x - {v.max():.2f}x)")
    return out


if __name__ == "__main__":
    rank() if sys.argv[1] == "rank" else live(sys.argv[2])
