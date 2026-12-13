"""Profit protection for the score strategy: the ratchet stop ("profit lock") and the reversal exit."""
import time

import numpy as np
import pytest

from bot import mt5_client as m
from bot.config import load_config
from bot.news import currencies_of, mentioned
from bot.strategy import Signal
from test_engine import ACCOUNT, SPEC, kinds, make_engine

BUY, SELL = m.POSITION_TYPE_BUY, m.POSITION_TYPE_SELL
R = 0.00100  # 100 points


def position(type_=BUY, open_=1.10000, sl=None, ticket=7, comment="bot BUY 0.80 R100", t_open=None, tp=None):
    sign = 1 if type_ == BUY else -1
    return {"ticket": ticket, "type": type_, "volume": 0.02, "price_open": open_, "sl": open_ - sign * R if sl is None else sl,
            "tp": open_ + sign * 3 * R if tp is None else tp, "symbol": "EURUSDm", "magic": 234000, "comment": comment,
            "time": int(time.time()) + 5 if t_open is None else t_open}


def tick(bid, spread=0.00012):
    return {"bid": bid, "ask": bid + spread, "time_msc": 1}


def engine(monkeypatch, **env):
    # a wide ATR so the ordinary 2 ATR trailing stop stays out of the way; no entry signal
    eng, st = make_engine(monkeypatch, **env)
    st.signal = Signal(None, 0.0, 0.0030, 0.0, {})
    return eng, st


def manage(eng, st, tk, positions):
    return eng._decide(st, tk, ACCOUNT, positions)


def test_defaults_for_the_score_strategy(monkeypatch):
    monkeypatch.delenv("SYMBOLS", raising=False)
    cfg = load_config()
    sc = cfg.symbols[0]
    assert (sc.tp_rr, sc.lock_at_r, sc.lock_giveback_r, sc.reversal_min_r, sc.reversal_score) == (3.0, 0.75, 0.5, 0.5, 0.2)
    names = [s.name for s in cfg.symbols]
    assert names == ["EURUSDm", "GBPUSDm", "AUDJPYm", "EURCADm", "XAUUSDm", "BTCUSDm"]
    by = {s.name: s for s in cfg.symbols}
    assert (by["BTCUSDm"].base_lot, by["BTCUSDm"].max_open_trades) == (0.01, 2)
    assert (by["XAUUSDm"].base_lot, by["XAUUSDm"].max_open_trades) == (0.01, 2)
    assert (by["EURUSDm"].base_lot, by["EURUSDm"].max_open_trades) == (0.02, 10)


def test_closed_bar_strategies_do_not_use_the_new_exits(monkeypatch):
    for name in ("trend", "scalp"):
        monkeypatch.setenv("STRATEGY", name)
        sc = load_config().symbols[0]
        assert sc.lock_at_r == 0.0 and sc.reversal_min_r == 0.0


def test_no_lock_before_the_trade_is_far_enough_in_profit(monkeypatch):
    eng, st = engine(monkeypatch)
    assert manage(eng, st, tick(1.10060), [position()]) == []  # +0.6 R < 0.75 R


def test_lock_moves_the_stop_behind_the_best_price(monkeypatch):
    eng, st = engine(monkeypatch)
    p = position()
    acts = manage(eng, st, tick(1.10080), [p])  # +0.8 R -> stop at +0.3 R
    assert kinds(acts) == ["modify"] and acts[0]["sl"] == pytest.approx(1.10030) and acts[0]["why"] == "profit lock"


def test_lock_ratchets_with_the_best_price_and_never_back(monkeypatch):
    eng, st = engine(monkeypatch)
    p = position()
    manage(eng, st, tick(1.10120), [p])  # best +1.2 R
    st.last_modify.clear()
    p["sl"] = 1.10070
    assert manage(eng, st, tick(1.10095), [p]) == []  # price fell back, stop stays at +0.7 R
    st.last_modify.clear()
    acts = manage(eng, st, tick(1.10200), [p])  # new best +2.0 R -> stop at +1.5 R
    assert acts[0]["sl"] == pytest.approx(1.10150)


def test_lock_works_for_sells_using_the_ask(monkeypatch):
    eng, st = engine(monkeypatch)
    p = position(SELL, comment="bot SELL 0.80 R100")
    acts = manage(eng, st, tick(1.09900 - 0.00012), [p])  # ask 1.09900 = +1.0 R -> stop at +0.5 R
    assert kinds(acts) == ["modify"] and acts[0]["sl"] == pytest.approx(1.09950)


def test_closes_at_market_when_price_is_back_at_the_lock_level_before_the_stop_got_there(monkeypatch):
    eng, st = engine(monkeypatch)
    p = position()
    st.best[p["ticket"]] = 0.0010  # it had been +1.0 R, so the lock level is +0.5 R; the stop is still at -1 R
    acts = manage(eng, st, tick(1.10050), [p])
    assert kinds(acts) == ["close"] and acts[0]["comment"] == "bot profit lock"


def test_initial_risk_from_comment_and_legacy_take_profit(monkeypatch):
    eng, st = engine(monkeypatch)
    assert eng._initial_risk(position(comment="bot BUY 0.74 R162"), SPEC) == pytest.approx(0.00162)
    legacy = position(comment="bot BUY 0.74", tp=1.10150)  # opened by the old version: TP at 1.5 R
    assert eng._initial_risk(legacy, SPEC) == pytest.approx(0.00100)
    assert eng._initial_risk({"comment": "", "tp": 0.0, "price_open": 1.1}, SPEC) == 0.0


def test_best_profit_is_rebuilt_from_bars_after_a_restart(monkeypatch):
    eng, st = engine(monkeypatch)
    t0 = int(eng.started_at) - 3000
    st.cache.data = {"time": np.array([t0, t0 + 300, t0 + 600]), "close": np.array([1.1, 1.1, 1.1]),
                     "high": np.array([1.1050, 1.1012, 1.1004]), "low": np.array([1.0990, 1.0998, 1.1000])}
    old = position(t_open=t0 + 100)  # opened during the first bar, before this process started
    assert eng._best_profit(st, old, 1.10030, 0.00012) == pytest.approx(0.0012)  # the entry bar's own high is ignored
    fresh = position(ticket=8)  # opened by this process: only what it has seen itself counts
    assert eng._best_profit(st, fresh, 1.10030, 0.00012) == pytest.approx(0.0003)


def reversal_engine(monkeypatch, closed_score, best_r):
    eng, st = engine(monkeypatch)
    st.closed_score, st.closed_bar_time = closed_score, 2000
    p = position(t_open=1500)
    st.best[p["ticket"]] = best_r * R
    return eng, st, p


def test_reversal_exit_takes_profit_when_the_score_stops_supporting_the_trade(monkeypatch):
    eng, st, p = reversal_engine(monkeypatch, closed_score=0.1, best_r=0.6)
    acts = manage(eng, st, tick(1.10040), [p])
    assert kinds(acts) == ["close"] and acts[0]["comment"] == "bot reversal exit"
    assert manage(eng, st, tick(1.10040), [p]) == []  # judged once per closed bar


def test_reversal_exit_waits_while_the_score_still_supports_the_trade(monkeypatch):
    eng, st, p = reversal_engine(monkeypatch, closed_score=0.5, best_r=0.6)
    assert manage(eng, st, tick(1.10040), [p]) == []
    st.closed_score, st.closed_bar_time = -0.3, 2300  # next bar closes against the trade
    assert kinds(manage(eng, st, tick(1.10040), [p])) == ["close"]


def test_reversal_exit_needs_the_trade_to_have_been_in_profit(monkeypatch):
    eng, st, p = reversal_engine(monkeypatch, closed_score=-0.5, best_r=0.3)
    assert manage(eng, st, tick(1.10010), [p]) == []


def test_reversal_exit_ignores_positions_opened_after_the_bar_closed(monkeypatch):
    eng, st, p = reversal_engine(monkeypatch, closed_score=-0.5, best_r=0.6)
    p["time"] = 2100
    assert manage(eng, st, tick(1.10040), [p]) == []


def test_reversal_exit_for_sells(monkeypatch):
    eng, st, _ = reversal_engine(monkeypatch, closed_score=0.4, best_r=0.6)
    p = position(SELL, ticket=9, comment="bot SELL 0.80 R100", t_open=1500)
    st.best[9] = 0.6 * R
    assert kinds(manage(eng, st, tick(1.09960), [p])) == ["close"]  # score +0.4 is against a sell (-0.4 <= 0.2)


def test_nothing_is_managed_while_the_market_is_closed(monkeypatch):
    eng, st = engine(monkeypatch)
    st.tick_changed_at = time.monotonic() - 10_000
    assert manage(eng, st, tick(1.10080), [position()]) == []


def test_new_orders_carry_the_stop_distance_and_a_3r_target(monkeypatch):
    eng, st = make_engine(monkeypatch)
    st.cache.data = {"time": np.array([1000]), "close": np.array([1.1])}
    acts = eng._decide(st, tick(1.10000), ACCOUNT, [])
    op = [a for a in acts if a["kind"] == "open"][0]
    assert op["tp_dist"] == pytest.approx(3 * op["sl_dist"])


def test_bitcoin_is_understood_by_the_news_scorer():
    assert currencies_of("BTCUSDm") == ("BTC", "USD")
    assert mentioned("bitcoin slides as crypto sells off", "BTC")


def test_first_tick_does_not_prove_the_market_is_open(monkeypatch):
    eng, st = engine(monkeypatch)
    st.tick_msc, st.tick_changed_at = 0, time.monotonic() - 10_000
    eng._track_tick(st, {"time_msc": 555})  # a closed market keeps repeating its last quote
    assert manage(eng, st, {**tick(1.10080), "time_msc": 555}, [position()]) == []
    eng._track_tick(st, {"time_msc": 556})  # a new quote arrives: live
    assert kinds(manage(eng, st, {**tick(1.10080), "time_msc": 556}, [position()])) == ["modify"]
