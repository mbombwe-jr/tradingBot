"""Parity check: drive the bot's real exit code (bot/engine.py) over the live trades on M1 bars and compare it with
the research replay of the same rule (live_whatif.py).

    python engine_replay.py data/live_review.json events.log [since-epoch]
"""
import os, sys, time
import numpy as np

for root in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.environ.get("BOT_ROOT", "/app")):
    sys.path.insert(0, root)
os.environ.setdefault("STRATEGY", "score")
os.environ.setdefault("NEWS_ENABLED", "false")
from bot import mt5_client as m  # noqa: E402
from bot.config import load_config  # noqa: E402
from bot.engine import TradingEngine  # noqa: E402
from bot.risk import SymbolSpec  # noqa: E402
from bot.strategy import Signal  # noqa: E402
from live_review import load  # noqa: E402
from live_whatif import RULES, m5_of, replay  # noqa: E402

RULE = "lock 0.75/0.5 + reversal exit, TP 3R"


def engine_trade(eng, st, tr, m1, m5, point):
    t, o, h, l, c, sp = m1["t"], m1["o"], m1["h"], m1["l"], m1["c"], m1["sp"]
    t5, score, atr5 = m5
    dr, e, R = tr["dir"], tr["p_in"], tr["R"]
    buy = dr == 1
    p = {"ticket": tr["t_in"] * 10 + (1 if buy else 2), "type": m.POSITION_TYPE_BUY if buy else m.POSITION_TYPE_SELL, "volume": tr["vol"],
         "price_open": e, "sl": tr["sl"], "tp": e + dr * 3 * R, "symbol": tr["sym"], "magic": 234000,
         "comment": f"bot X 0.80 R{round(R / point)}", "time": tr["t_in"]}
    st.best.pop(p["ticket"], None); st.reversal_checked.pop(p["ticket"], None)
    j0 = np.searchsorted(t, tr["t_in"], side="right")

    def feed(bid, s):
        st.last_modify.clear()
        for act in eng._trailing_actions(st, {"bid": bid, "ask": bid + s}, [p], time.monotonic()):
            if act["kind"] == "close":
                return bid if buy else bid + s
            p["sl"] = act["sl"]
        return None

    for j in range(j0, len(t)):
        s = sp[j]
        if buy:
            if l[j] <= p["sl"]:
                return min(p["sl"], o[j])
            if h[j] >= p["tp"]:
                return p["tp"]
        else:
            if h[j] + s >= p["sl"]:
                return max(p["sl"], o[j] + s)
            if l[j] + s <= p["tp"]:
                return p["tp"]
        k = np.searchsorted(t5, t[j] + 60 - 300, side="right") - 1
        st.signal = Signal(None, 0.0, float(atr5[k]) if k >= 0 and np.isfinite(atr5[k]) else R / 1.5, 0.0, {})
        for bid in ((h[j] if buy else l[j]), c[j]):  # best price of the minute first, then where it ended
            px = feed(bid, s)
            if px is not None:
                return px
        if (t[j] + 60) % 300 == 0 and k >= 60 and t5[k] == t[j] + 60 - 300 and j + 1 < len(t):
            st.closed_score, st.closed_bar_time = float(score[k]), int(t[j] + 60)
            if eng._reversal_exits(st, [p]):
                return o[j + 1] + (sp[j + 1] if not buy else 0.0)
        if tr["reason"] == "bot" and t[j] + 60 > tr["t_out"]:
            return tr["p_out"]
    return c[-1] if buy else c[-1] + sp[-1]


if __name__ == "__main__":
    since = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    raw, trades = load(sys.argv[1], sys.argv[2], since)
    trades = [x for x in trades if x["sl"] is not None]
    cfg = load_config()
    eng = TradingEngine(cfg, None, None)
    eng.started_at = 0
    res_e, res_r = [], []
    cache = {}
    for tr in trades:
        tr["R"] = abs(tr["p_in"] - tr["sl"])
        s = tr["sym"]
        if s not in cache:
            mm = raw["m1"][s]; pt = raw["info"][s]["point"]
            m1 = dict(t=np.array(mm["time"]), o=np.array(mm["open"]), h=np.array(mm["high"]), l=np.array(mm["low"]), c=np.array(mm["close"]),
                      sp=np.array(mm["spread"], float) * pt)
            cache[s] = (m1, m5_of(s, mm), pt, SymbolSpec.from_info(s, raw["info"][s]))
        m1, m5, pt, spec = cache[s]
        st = eng.states[s]; st.spec = spec
        px = engine_trade(eng, st, tr, m1, m5, pt)
        res_e.append(tr["dir"] * (px - tr["p_in"]) * tr["usd"])
        px2, _ = replay(tr, m1, m5, pt, **RULES[RULE])
        res_r.append(tr["dir"] * (px2 - tr["p_in"]) * tr["usd"])
    e, r = np.array(res_e), np.array(res_r)
    print(f"{len(trades)} real trades, rule: {RULE}")
    print(f"  bot engine code : total ${e.sum():+.2f}, win {np.mean(e > 0):.0%}, avg win ${e[e > 0].mean():.2f}, avg loss ${e[e <= 0].mean():.2f}")
    print(f"  research replay : total ${r.sum():+.2f}, win {np.mean(r > 0):.0%}, avg win ${r[r > 0].mean():.2f}, avg loss ${r[r <= 0].mean():.2f}")
    d = e - r
    print(f"  per-trade correlation {np.corrcoef(e, r)[0, 1]:.3f}; identical within 1 cent on {np.mean(np.abs(d) < 0.01):.0%} of trades; largest difference ${np.abs(d).max():.2f}; mean difference ${d.mean():+.4f}")
