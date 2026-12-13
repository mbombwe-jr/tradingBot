import time

import numpy as np
import pytest

from bot import mt5_client as m
from bot.config import load_config
from bot.engine import TradingEngine
from bot.market import BarCache
from bot.risk import SymbolSpec
from bot.strategy import Signal

SPEC = SymbolSpec("EURUSDm", 0.00001, 5, 0.00001, 1.0, 0.01, 100.0, 0.01, 0, 1, 4)
TICK = {"bid": 1.10000, "ask": 1.10012, "time_msc": 1}
ACCOUNT = {"balance": 1000.0, "equity": 1000.0, "margin_free": 900.0, "margin_level": 0.0,
           "margin_mode": m.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, "login": 1, "server": "s", "currency": "USD", "leverage": 100}


class FakeClient:
    def __init__(self):
        self.sent = []

    async def one(self, fn, *args, **kwargs):
        if fn == "order_send":
            self.sent.append(kwargs)
            return {"retcode": m.RETCODE_DONE}
        if fn == "order_calc_margin":
            return 100.0
        if fn == "account_info":
            return ACCOUNT
        if fn == "symbol_info_tick":
            return TICK
        return None


def make_engine(monkeypatch, symbols="EURUSDm", **env):
    monkeypatch.setenv("SYMBOLS", symbols)
    monkeypatch.setenv("NEWS_ENABLED", "false")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    eng = TradingEngine(load_config(), FakeClient(), None)
    st = eng.states["EURUSDm"]
    st.spec = SPEC
    st.tick_changed_at = time.monotonic()
    st.cache = BarCache(300, 300)
    st.cache.data = {"time": np.array([1000]), "close": np.array([1.1])}
    st.signal = Signal("BUY", 0.9, 0.0008, 0.9, {})
    return eng, st


def pos(type_, sl=None, ticket=1):
    if sl is None:  # a stop already tighter than the trailing level, so no modify is triggered
        sl = 1.0990 if type_ == m.POSITION_TYPE_BUY else 1.1015
    return {"ticket": ticket, "type": type_, "volume": 0.05, "sl": sl, "tp": 1.2, "symbol": "EURUSDm", "magic": 234000}


def kinds(actions):
    return [a["kind"] for a in actions]


def test_opens_with_sl_tp_and_risk_limits(monkeypatch):
    eng, st = make_engine(monkeypatch)
    acts = eng._decide(st, TICK, ACCOUNT, [])
    assert kinds(acts) == ["open"]
    o = acts[0]
    assert 0.02 <= o["lot"] <= 0.1 and o["tp_dist"] == pytest.approx(o["sl_dist"] * st.cfg.tp_rr)


def test_cooldown_and_bar_dedupe(monkeypatch):
    eng, st = make_engine(monkeypatch)
    assert kinds(eng._decide(st, TICK, ACCOUNT, [])) == ["open"]
    assert eng._decide(st, TICK, ACCOUNT, []) == []       # cooldown
    st.last_attempt = 0
    st.last_entry_bar = (1000, "BUY")
    assert eng._decide(st, TICK, ACCOUNT, []) == []       # same bar/direction
    assert st.last_skip == "already entered on this bar"


def test_threshold_spread_and_stale_guards(monkeypatch):
    eng, st = make_engine(monkeypatch)
    st.signal = Signal("BUY", 0.5, 0.0008, 0.5, {})
    assert eng._decide(st, TICK, ACCOUNT, []) == []
    st.signal = Signal("BUY", 0.9, 0.0008, 0.9, {})
    assert eng._decide(st, {**TICK, "ask": 1.1010}, ACCOUNT, []) == [] and "spread" in st.last_skip
    st.tick_changed_at = time.monotonic() - 1000
    assert eng._decide(st, TICK, ACCOUNT, []) == [] and "stale" in st.last_skip


def test_netting_does_not_stack_but_reverses(monkeypatch):
    eng, st = make_engine(monkeypatch)
    netting = {**ACCOUNT, "margin_mode": m.ACCOUNT_MARGIN_MODE_RETAIL_NETTING}
    assert eng._decide(st, TICK, netting, [pos(m.POSITION_TYPE_BUY)]) == []
    assert "netting" in st.last_skip
    st.last_attempt = 0
    acts = eng._decide(st, TICK, netting, [pos(m.POSITION_TYPE_SELL)])
    assert kinds(acts) == ["close", "open"]


def test_reverse_can_be_disabled(monkeypatch):
    eng, st = make_engine(monkeypatch, REVERSE_ON_OPPOSITE="false")
    assert eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_SELL)]) == []


def test_hedging_respects_max_open(monkeypatch):
    eng, st = make_engine(monkeypatch, MAX_OPEN_TRADES="2")
    two = [pos(m.POSITION_TYPE_BUY, ticket=1), pos(m.POSITION_TYPE_BUY, ticket=2)]
    assert eng._decide(st, TICK, ACCOUNT, two) == []
    assert st.last_skip == "max open trades"


def test_trailing_distance_respects_minimum_sl(monkeypatch):
    eng, st = make_engine(monkeypatch)
    st.signal = Signal(None, 0.0, 0.00001, 0.0, {})   # tiny ATR
    acts = eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_BUY, sl=1.0900)])
    assert acts[0]["sl"] == pytest.approx(1.10000 - 80 * SPEC.point)


def test_trailing_stop_only_ratchets_forward(monkeypatch):
    eng, st = make_engine(monkeypatch)
    st.signal = Signal(None, 0.0, 0.0005, 0.0, {})
    # buy with stop far below: trail = 0.001 -> new sl 1.0990
    acts = eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_BUY, sl=1.0900)])
    assert kinds(acts) == ["modify"] and acts[0]["sl"] == pytest.approx(1.0990)
    st.last_modify.clear()
    assert eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_BUY, sl=1.0995)]) == []   # would loosen
    # sell
    acts = eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_SELL, sl=1.2)])
    assert acts[0]["sl"] == pytest.approx(1.10112)


async def test_execute_sends_orders_in_order(monkeypatch):
    eng, st = make_engine(monkeypatch)
    acts = eng._decide(st, TICK, ACCOUNT, [pos(m.POSITION_TYPE_SELL)])
    await eng._execute("EURUSDm", acts)
    sent = eng.client.sent
    assert len(sent) == 2
    assert sent[0]["position"] == 1 and sent[0]["type"] == m.ORDER_TYPE_BUY      # closing the short
    assert sent[1]["type"] == m.ORDER_TYPE_BUY and sent[1]["sl"] < sent[1]["price"] < sent[1]["tp"]
    assert st.trades_today == 1 and st.last_entry_bar == (1000, "BUY")


async def test_dry_run_sends_nothing(monkeypatch):
    eng, st = make_engine(monkeypatch, DRY_RUN="true")
    await eng._execute("EURUSDm", eng._decide(st, TICK, ACCOUNT, []))
    assert eng.client.sent == [] and st.trades_today == 1
