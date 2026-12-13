import numpy as np
import pytest

from bot import mt5_client as m
from bot.config import load_config
from bot.risk import SymbolSpec, calculate_lot, fit_stop_to_balance
from bot.scalp import analyze_scalp
from bot.strategy import Signal
from test_engine import ACCOUNT, kinds, make_engine, pos

GOLD = SymbolSpec("XAUUSDm", 0.001, 3, 0.001, 0.1, 0.01, 200.0, 0.01, 0, 3, 4)
BAR = 300


def series(last_move, hour=10, n=200, seed=5, forming=0.0):
    """Quiet ranging M5 series; the last *closed* bar closes `last_move` away from the mean, at `hour` UTC."""
    rng = np.random.default_rng(seed)
    c = 4000 + rng.normal(0, 0.5, n)
    c[-1] += last_move
    c = np.concatenate((c, [c[-1] + forming]))  # the still-forming bar
    t = (20000 * 86400 + hour * 3600) + (np.arange(len(c)) - (len(c) - 2)) * BAR  # closed bar opens at `hour`:00
    o = np.concatenate(([c[0]], c[:-1]))
    return t, o, np.maximum(o, c) + 0.2, np.minimum(o, c) - 0.2, c


def test_fades_a_stretched_close_in_session():
    buy = analyze_scalp(*series(-3.0))
    assert buy.direction == "BUY" and buy.confidence == 1.0 and buy.exit_short and not buy.exit_long
    sell = analyze_scalp(*series(+3.0))
    assert sell.direction == "SELL" and sell.exit_long and not sell.exit_short


def test_no_signal_outside_session_or_when_not_stretched():
    assert analyze_scalp(*series(-3.0, hour=21)).direction is None   # rollover / Asian: out of hours
    assert analyze_scalp(*series(-3.0, hour=6)).direction is None
    assert analyze_scalp(*series(0.1)).direction is None


def test_no_signal_in_a_strong_trend():
    n = 200
    c = 4000 + np.arange(n) * 0.6 + np.random.default_rng(1).normal(0, 0.2, n)
    c[-1] -= 2.5
    c = np.concatenate((c, [c[-1]]))
    t = 20000 * 86400 + 10 * 3600 + (np.arange(len(c)) - (len(c) - 2)) * BAR
    o = np.concatenate(([c[0]], c[:-1]))
    assert analyze_scalp(t, o, np.maximum(o, c) + 0.2, np.minimum(o, c) - 0.2, c).direction is None  # ADX >= 30


def test_forming_bar_and_short_history_are_ignored():
    assert analyze_scalp(*series(0.0, forming=-5.0)).direction is None
    assert analyze_scalp(*(a[-60:] for a in series(-3.0))) is None


def test_default_is_the_frequent_score_scalper_with_gold(monkeypatch):
    monkeypatch.delenv("SYMBOLS", raising=False)
    monkeypatch.delenv("STRATEGY", raising=False)
    cfg = load_config()
    assert cfg.strategy == "score" and cfg.timeframe == "M5"
    assert [s.name for s in cfg.symbols] == ["EURUSDm", "GBPUSDm", "AUDJPYm", "EURCADm", "XAUUSDm", "BTCUSDm"]
    sc = cfg.symbols[-2]
    assert (sc.fixed_risk, sc.min_stop_atr, sc.tp_rr, sc.trail_atr_mult) == (0.0, 0.0, 3.0, 2.0)
    # gold under the score strategy on $100: 0.01 lot when the stop fits the 5% cap, nothing otherwise
    assert calculate_lot(0.9, 3.9, GOLD, sc, 100, 90, 0, 20, 5) == pytest.approx(0.01)
    assert calculate_lot(0.9, 7.5, GOLD, sc, 100, 90, 0, 20, 5) == 0.0


def test_scalp_config(monkeypatch):
    monkeypatch.delenv("SYMBOLS", raising=False)
    monkeypatch.setenv("STRATEGY", "scalp")
    cfg = load_config()
    sc = cfg.symbols[0]
    assert [s.name for s in cfg.symbols] == ["XAUUSDm"]  # FX scalping lost money in every backtest
    assert (cfg.timeframe, cfg.bars, cfg.entry_window, cfg.max_hold_bars, cfg.scalp_hours) == ("M5", 300, 45, 15, (7, 17))
    assert (sc.sl_atr_mult, sc.tp_rr, sc.trail_atr_mult, sc.fixed_risk, sc.max_spread_sl_fraction) == (2.5, 0.0, 0.0, 0.01, 0.10)
    assert (sc.max_risk_at_min_lot, sc.min_stop_atr) == (0.05, 1.0)


def scalp_cfg(monkeypatch):
    monkeypatch.setenv("STRATEGY", "scalp")
    return load_config().symbols[0]


def test_stop_is_fitted_to_the_balance(monkeypatch):
    c = scalp_cfg(monkeypatch)
    # $100: 5% = $5 = a $5.00 move on 0.01 lot. ATR 4 -> the 2.5 ATR stop ($10) is tightened to $5 (1.25 ATR)
    assert fit_stop_to_balance(10.0, 4.0, GOLD, c, 100) == pytest.approx(5.0)
    assert calculate_lot(1.0, 5.0, GOLD, c, 100, 90, 0, 20, 5) == pytest.approx(0.01)  # exactly at the cap is allowed
    # ATR 6: $5 would be only 0.83 ATR, inside one bar's noise -> skip
    assert fit_stop_to_balance(15.0, 6.0, GOLD, c, 100) == 0.0
    # a bigger account keeps the full tested stop
    assert fit_stop_to_balance(10.0, 4.0, GOLD, c, 400) == pytest.approx(10.0)
    # a shrinking account trades less: at $60 the cap is $3, so only ATR <= 3 qualifies
    assert fit_stop_to_balance(10.0, 4.0, GOLD, c, 60) == 0.0
    assert fit_stop_to_balance(7.0, 2.8, GOLD, c, 60) == pytest.approx(3.0)


def test_other_strategies_keep_the_plain_skip(monkeypatch):
    monkeypatch.setenv("STRATEGY", "trend")
    c = load_config().symbols[0]
    assert c.min_stop_atr == 0.0 and fit_stop_to_balance(37.0, 18.0, GOLD, c, 100) == 37.0


GOLD_TICK = {"bid": 4000.0, "ask": 4000.24, "time_msc": 1, "time": 1000 + 20}


def scalp_engine(monkeypatch, **sig):
    eng, st = make_engine(monkeypatch, STRATEGY="scalp")
    st.spec = GOLD
    st.signal = Signal(**{"direction": "BUY", "confidence": 1.0, "atr": 5.0, "score": 1.0, "details": {}, **sig})
    return eng, st


RICH = {**ACCOUNT, "balance": 1000.0, "equity": 1000.0, "margin_free": 900.0}


def test_scalp_entry_uses_stop_without_target(monkeypatch):
    eng, st = scalp_engine(monkeypatch)
    op = [a for a in eng._decide(st, GOLD_TICK, RICH, []) if a["kind"] == "open"][0]
    assert op["sl_dist"] == pytest.approx(12.5) and op["tp_dist"] == 0.0 and op["lot"] == pytest.approx(0.01)


SMALL = {**ACCOUNT, "balance": 100.0, "equity": 100.0, "margin_free": 95.0}


def test_scalp_tightens_the_stop_on_a_100_dollar_account(monkeypatch):
    eng, st = scalp_engine(monkeypatch)  # ATR 5: the tested 12.5 stop would lose $12.5 of $100
    op = [a for a in eng._decide(st, GOLD_TICK, SMALL, []) if a["kind"] == "open"][0]
    assert op["sl_dist"] == pytest.approx(5.0) and op["tp_dist"] == 0.0 and op["lot"] == pytest.approx(0.01)


def test_scalp_skips_when_too_volatile_for_the_balance(monkeypatch):
    eng, st = scalp_engine(monkeypatch, atr=6.5)
    assert kinds(eng._decide(st, GOLD_TICK, SMALL, [])) == []
    assert "too volatile for balance" in st.last_skip and "cap 5%" in st.last_skip


def test_scalp_spread_gate_and_entry_window(monkeypatch):
    eng, st = scalp_engine(monkeypatch)
    wide = {**GOLD_TICK, "ask": 4002.0}  # $2 spread > 10% of a $12.5 stop
    assert kinds(eng._decide(st, wide, RICH, [])) == [] and "spread too wide" in st.last_skip
    late = {**GOLD_TICK, "time": 1000 + 120}
    assert kinds(eng._decide(st, late, RICH, [])) == [] and "stale" in st.last_skip


def test_scalp_time_stop_and_mean_exit(monkeypatch):
    eng, st = scalp_engine(monkeypatch, direction=None, confidence=0.0, score=0.0)
    old = {**pos(m.POSITION_TYPE_BUY), "time": GOLD_TICK["time"] - 15 * BAR}
    acts = eng._decide(st, GOLD_TICK, RICH, [old])
    assert kinds(acts) == ["close"] and acts[0]["comment"] == "bot time exit"
    fresh = {**pos(m.POSITION_TYPE_BUY), "time": GOLD_TICK["time"] - 3 * BAR}
    assert eng._decide(st, GOLD_TICK, RICH, [fresh]) == []
    eng2, st2 = scalp_engine(monkeypatch, direction=None, confidence=0.0, score=0.0, exit_long=True)
    assert kinds(eng2._decide(st2, GOLD_TICK, RICH, [fresh])) == ["close"]  # price is back at the mean


# ---------------------------------------------------------------- end to end through the fake bridge

import time

from aiohttp import web
from aiohttp.test_utils import TestServer

from bot.engine import TradingEngine
from test_integration import FakeBridge

GOLD_INFO = {"point": 0.001, "digits": 3, "trade_tick_size": 0.001, "trade_tick_value": 0.1, "volume_min": 0.01,
             "volume_max": 200.0, "volume_step": 0.01, "trade_stops_level": 0, "filling_mode": 3, "trade_mode": 4}


class GoldBridge(FakeBridge):
    def __init__(self, balance, trade_mode=0):
        super().__init__()
        self.account = {"balance": balance, "equity": balance, "margin_free": balance * 0.9, "margin_level": 0.0, "margin_mode": 2,
                        "login": 1, "server": "x", "currency": "USD", "leverage": 2000, "trade_mode": trade_mode}
        t, o, h, l, c = series(-3.0)
        self.cols = {"time": t.tolist(), "open": o.tolist(), "high": h.tolist(), "low": l.tolist(), "close": c.tolist(),
                     "tick_volume": [10] * len(c)}

    def handle(self, c):
        fn, args = c["fn"], c.get("args", [])
        if fn == "account_info":
            return self.account
        if fn == "symbol_info":
            return GOLD_INFO
        if fn == "symbol_info_tick":
            self.tick_n += 1
            bid = self.cols["close"][-1]
            return {"bid": bid, "ask": bid + 0.15, "time_msc": self.tick_n, "time": self.cols["time"][-1] + 10}
        if fn == "copy_rates_from_pos":
            return {"__rates__": True, "columns": {k: v[-args[3]:] for k, v in self.cols.items()}}
        return super().handle(c)


async def run_scalper(monkeypatch, bridge, polls=4):
    app = web.Application()
    app.router.add_post("/rpc", bridge.rpc)
    server = TestServer(app)
    await server.start_server()
    for k, v in {"STRATEGY": "scalp", "NEWS_ENABLED": "false", "BRIDGE_URL": str(server.make_url(""))}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("SYMBOLS", raising=False)
    cfg = load_config()
    client = m.MT5Client(cfg.bridge_url)
    eng = TradingEngine(cfg, client, None)
    try:
        for _ in range(polls):
            await eng.tick()
    finally:
        await client.close()
        await server.close()
    return eng


async def test_end_to_end_gold_scalp_order(monkeypatch, caplog):
    bridge = GoldBridge(balance=40.0)  # cap = $2.00, below the 2.5 ATR stop of this series but above 1 ATR
    with caplog.at_level("WARNING"):
        eng = await run_scalper(monkeypatch, bridge)
    assert len(bridge.orders) == 1  # one entry per bar, even though the fake bridge never reports the position
    o = bridge.orders[0]
    assert (o["symbol"], o["type"], o["volume"], o["tp"]) == ("XAUUSDm", m.ORDER_TYPE_BUY, 0.01, 0.0)
    assert o["price"] - o["sl"] == pytest.approx(2.0, abs=0.002)  # exactly 5% of $40 at 0.01 lot
    assert eng.states["XAUUSDm"].signal.atr * 2.5 > 2.0 > eng.states["XAUUSDm"].signal.atr
    assert "REAL account" not in caplog.text


async def test_real_account_gets_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING"):
        await run_scalper(monkeypatch, GoldBridge(balance=500.0, trade_mode=2), polls=2)
    assert "REAL account" in caplog.text
