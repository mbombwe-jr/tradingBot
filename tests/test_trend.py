import time

import numpy as np
import pytest

from bot import mt5_client as m
from bot.config import load_config
from bot.risk import SymbolSpec, calculate_lot, min_lot_risk
from bot.trend import analyze_trend
from test_engine import ACCOUNT, SPEC, TICK, make_engine, pos, kinds


def bars(closes, wick=0.0004):
    c = np.asarray(closes, dtype=float)
    o = np.concatenate(([c[0]], c[:-1]))
    return o, np.maximum(o, c) + wick, np.minimum(o, c) - wick, c


def uptrend(n=320, breakout=True, seed=1):
    rng = np.random.default_rng(seed)
    c = 1.10 + np.cumsum(rng.normal(0.0001, 0.0003, n))
    c = np.concatenate((c, [c[-1] + (0.01 if breakout else 0.0)]))  # closed breakout bar
    return np.concatenate((c, [c[-1]]))  # plus the still-forming bar


def test_breakout_in_trend_direction():
    sig = analyze_trend(*bars(uptrend()))
    assert sig.direction == "BUY" and sig.confidence == 1.0 and sig.atr > 0
    sell = analyze_trend(*bars(2.2 - uptrend()))
    assert sell.direction == "SELL"


def test_no_signal_without_breakout_or_enough_bars():
    quiet = np.full(330, 1.1) + np.random.default_rng(3).normal(0, 0.0001, 330)
    assert analyze_trend(*bars(quiet)).direction is None
    assert analyze_trend(*(a[:100] for a in bars(uptrend()))) is None


def test_forming_bar_cannot_trigger_a_breakout():
    c = uptrend(breakout=False)
    c[-1] += 0.05  # the still-forming bar spikes far above the channel
    assert analyze_trend(*bars(c)).direction is None


def test_breakout_against_ema_trend_is_ignored():
    c = uptrend(breakout=False)
    c = np.concatenate((np.linspace(1.3, 1.1, len(c) - 1), [1.1]))  # downtrend, then a bounce
    c[-2] = c[-3] + 0.02  # closed bar above the 30-bar channel but still below EMA200
    sig = analyze_trend(*bars(c))
    assert sig.direction is None


def test_channel_exit_flags():
    c = uptrend(breakout=False)
    c[-2] = c[-3] - 0.02  # closed bar breaks below the 10-bar low
    sig = analyze_trend(*bars(c))
    assert sig.exit_long and not sig.exit_short


def test_trend_config_defaults(monkeypatch):
    monkeypatch.delenv("SYMBOLS", raising=False)
    monkeypatch.setenv("STRATEGY", "trend")
    monkeypatch.setenv("TP_RR", "1.5")
    monkeypatch.setenv("TRAIL_ATR_MULT", "2")
    cfg = load_config()
    sc = cfg.symbols[0]
    assert cfg.timeframe == "H4" and cfg.bars == 600
    assert "XAUUSDm" in [s.name for s in cfg.symbols]
    assert (sc.sl_atr_mult, sc.tp_rr, sc.trail_atr_mult, sc.fixed_risk, sc.max_risk_at_min_lot) == (2.0, 0.0, 0.0, 0.01, 0.05)


def test_unknown_strategy_rejected(monkeypatch):
    monkeypatch.setenv("STRATEGY", "yolo")
    with pytest.raises(ValueError):
        load_config()


GOLD = SymbolSpec("XAUUSDm", 0.001, 3, 0.001, 0.1, 0.01, 200.0, 0.01, 0, 3, 4)


def test_min_lot_cap_protects_small_account(monkeypatch):
    monkeypatch.setenv("STRATEGY", "trend")
    c = load_config().symbols[0]
    # EURUSD: 49 pip stop, 0.01 lot loses $4.90 = 4.9% of $100 -> allowed; 60 pip stop = 6% -> refused
    assert calculate_lot(1, 0.0049, SPEC, c, 100, 90, 0, 20, 5) == pytest.approx(0.01)
    assert calculate_lot(1, 0.0060, SPEC, c, 100, 90, 0, 20, 5) == 0.0
    # Gold: a $37 H4 stop at 0.01 lot is a 37% loss of $100
    assert min_lot_risk(37.0, GOLD, 100) == pytest.approx(0.37)
    assert calculate_lot(1, 37.0, GOLD, c, 100, 90, 0, 20, 5) == 0.0
    # ... but a larger account can size it by risk
    assert calculate_lot(1, 37.0, GOLD, c, 5000, 4000, 0, 20, 5) == pytest.approx(0.01)  # $50 risk budget / $3,700 per lot -> 0.01


def test_legacy_sizing_is_capped_too(monkeypatch):
    c = load_config().symbols[0]  # STRATEGY=score
    # the legacy 0.02-lot floor on gold with a $12 stop would risk $24 of a $100 balance
    assert calculate_lot(0.9, 12.0, GOLD, c, 100, 90, 0, 20, 5) == 0.0
    assert calculate_lot(0.9, 2.0, GOLD, c, 100, 90, 0, 20, 5) == pytest.approx(0.02)


def trend_engine(monkeypatch, **sig):
    from bot.strategy import Signal
    eng, st = make_engine(monkeypatch, STRATEGY="trend")
    st.signal = Signal(**{"direction": "BUY", "confidence": 1.0, "atr": 0.0020, "score": 1.0, "details": {}, **sig})
    return eng, st


TICK_NEW_BAR = {**TICK, "time": 1000 + 60}


def test_trend_entry_has_no_tp_and_fixed_risk(monkeypatch):
    eng, st = trend_engine(monkeypatch)
    acts = eng._decide(st, TICK_NEW_BAR, ACCOUNT, [])
    op = [a for a in acts if a["kind"] == "open"][0]
    assert op["tp_dist"] == 0.0 and op["sl_dist"] == pytest.approx(0.0040)
    assert op["lot"] == pytest.approx(0.02)  # 1% of $1000 = $10 over a 0.0040 stop ($400 per lot) = 0.025 -> 0.02


def test_trend_entry_rejected_after_window(monkeypatch):
    eng, st = trend_engine(monkeypatch)
    late = {**TICK, "time": 1000 + 3600}
    assert kinds(eng._decide(st, late, ACCOUNT, [])) == [] and "stale" in st.last_skip


def test_trend_does_not_stack_positions_or_trail(monkeypatch):
    eng, st = trend_engine(monkeypatch)
    assert kinds(eng._decide(st, TICK_NEW_BAR, ACCOUNT, [pos(m.POSITION_TYPE_BUY)])) == []
    assert st.last_skip.startswith("position already open")


def test_trend_channel_exit_closes_position(monkeypatch):
    eng, st = trend_engine(monkeypatch, direction=None, confidence=0.0, score=0.0, exit_long=True)
    acts = eng._decide(st, TICK_NEW_BAR, ACCOUNT, [pos(m.POSITION_TYPE_BUY)])
    assert kinds(acts) == ["close"] and acts[0]["comment"] == "bot trend exit"
    assert eng._decide(st, TICK_NEW_BAR, ACCOUNT, [pos(m.POSITION_TYPE_SELL)]) == []  # exit_long does not touch shorts


def test_trend_opposite_breakout_closes_once_then_opens(monkeypatch):
    eng, st = trend_engine(monkeypatch, direction="SELL", score=-1.0, exit_long=True)
    acts = eng._decide(st, TICK_NEW_BAR, ACCOUNT, [pos(m.POSITION_TYPE_BUY)])
    assert kinds(acts) == ["close", "open"]


def test_trend_skip_reason_when_stop_too_wide_for_balance(monkeypatch):
    eng, st = trend_engine(monkeypatch, atr=0.0030)  # 0.0060 stop: 0.01 lot loses $6 of $100
    small = {**ACCOUNT, "balance": 100.0, "equity": 100.0, "margin_free": 95.0}
    assert kinds(eng._decide(st, TICK_NEW_BAR, small, [])) == []
    assert "stop too wide" in st.last_skip
