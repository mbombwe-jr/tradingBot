import numpy as np
from scalp import *
from lib import portfolio
KW = dict(z=2.0, sl_atr=2.5, adx_max=30, use_rsi2=True, gate=0.10)
def rand_rev(d, seed=0, p=0.01, sl_atr=2.5, n=20, max_bars=15, h0=7, h1=17, gate=0.1):
    rng = np.random.default_rng(seed); c = d["c"]; m = sma(c, n)
    e = np.where((rng.random(len(c)) < p) & sess(d, h0, h1), rng.choice([-1, 1], len(c)), 0).astype(int)
    return dict(entry=e, stop_dist=I(d)["atr"] * sl_atr, exit_long=np.nan_to_num(c >= m).astype(bool), exit_short=np.nan_to_num(c <= m).astype(bool), max_bars=max_bars, max_spread_frac=gate)
print("CANDIDATE gold M5 reversion", KW)
for slip in (0.0, 0.5):
    seg, per = run(["XAUUSDm"], "M5", reversion, slip=slip, **dict(KW))
    print(f" spread x{1+slip:.1f}: train {fmt(seg['train'])} | val {fmt(seg['val'])} | FINAL (held out) {fmt(seg['final'])}  win {np.mean(np.array(seg['final'])>0):.0%}")
# random control on the same segments
d = load_scalp("XAUUSDm", "M5"); c1, c2 = segments(d); rs = []
for sd in range(60):
    cfg = rand_rev(d, seed=sd); trs = simulate(d, cfg.pop("entry"), cfg.pop("stop_dist"), **cfg)
    rs.append([np.mean([x[2] for x in trs if lo <= x[0] < hi]) for lo, hi in ((0, c1), (c1, c2), (c2, 1 << 62))])
rs = np.array(rs)
seg, _ = run(["XAUUSDm"], "M5", reversion, **dict(KW)); f = np.mean(seg["final"])
print(f" random-entry control (60 seeds, same exits/stop/gate): mean train {rs[:,0].mean():+.3f} val {rs[:,1].mean():+.3f} FINAL {rs[:,2].mean():+.3f} (sd {rs[:,2].std():.3f}); strategy FINAL {f:+.3f} beats {(rs[:,2]<f).mean():.0%} of random runs")
# by month in the final segment
dd, trs = run_one("XAUUSDm", "M5", reversion, **dict(KW))
fin = [x for x in trs if x[0] >= c2]; mo = {}
for x in fin: mo.setdefault(int(x[0] // 2629800), []).append(x[2])
print(" FINAL segment by month (n, exp R):", [(len(v), round(float(np.mean(v)), 2)) for k, v in sorted(mo.items())])
# $100 account over the final segment / the whole year
sp = {"XAUUSDm": dict(tick_size=d["tick_size"], tick_value=d["tick_value"], vmin=d["vmin"], vstep=d["vstep"])}
print(" median stop distance (USD):", round(float(np.median([x[3] for x in trs])), 2), "=> $ lost per 0.01 lot at the stop")
for label, t0 in (("final segment", c2), ("whole year", 0)):
    for cap in (0.05, 0.10, 0.15):
        r = portfolio({"XAUUSDm": trs}, sp, 100.0, 0.01, cap, 6, t_from=t0)
        print(f" $100, {label:13s}, cap {cap:.0%}: final ${r['final']:.0f} maxDD {r['maxdd']:.0%} trades {r['taken']} skipped {r['skipped']}")
