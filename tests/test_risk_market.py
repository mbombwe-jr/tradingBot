import numpy as np

from bot.config import load_config
from bot.market import BarCache
from bot.risk import SymbolSpec, calculate_lot, fit_to_margin, normalize_volume, stop_distances

SPEC = SymbolSpec("EURUSDm", 0.00001, 5, 0.00001, 1.0, 0.01, 100.0, 0.01, 0, 1, 4)


def cfg():
    return load_config().symbols[0]


def test_normalize_volume():
    assert normalize_volume(0.057, SPEC) == 0.05
    assert normalize_volume(0.0001, SPEC) == 0.01
    assert normalize_volume(500, SPEC) == 100.0


def test_stop_distance_respects_minimum_and_stops_level():
    sl, tp = stop_distances(0.0001, SPEC, cfg(), spread=0.00012)
    assert sl >= 80 * SPEC.point and abs(tp - sl * cfg().tp_rr) < 1e-12
    wide = SymbolSpec(**{**SPEC.__dict__, "stops_level": 500})
    assert stop_distances(0.0001, wide, cfg(), 0.0)[0] >= 500 * wide.point


def test_lot_sizing_limits():
    c = cfg()
    lot = calculate_lot(0.9, 0.0010, SPEC, c, 1000, 900, 0, 20, 5)
    assert c.base_lot <= lot <= c.max_lot
    assert calculate_lot(0.9, 0.0010, SPEC, c, 10, 900, 0, 20, 5) == 0.0      # balance too low
    assert calculate_lot(0.9, 0.0010, SPEC, c, 1000, 2, 0, 20, 5) == 0.0      # free margin too low
    assert calculate_lot(0.9, 0.0010, SPEC, c, 1000, 900, 80, 20, 5) == 0.0   # margin level < 100


def test_fit_to_margin():
    assert fit_to_margin(0.1, 100.0, 1000, SPEC) == 0.1
    assert fit_to_margin(0.1, 1000.0, 100, SPEC) == 0.05
    assert fit_to_margin(0.1, 10000.0, 100, SPEC) == 0.0


def rates(times, base=1.0):
    n = len(times)
    col = {"time": times, "open": [base] * n, "high": [base + 0.1] * n, "low": [base - 0.1] * n,
           "close": [base + i * 0.001 for i in range(n)], "tick_volume": [1] * n}
    return {"__rates__": True, "columns": col}


def test_bar_cache_incremental_merge_and_gap():
    cache = BarCache(5, 60)
    assert cache.request_count() == 5
    assert cache.update(rates([0, 60, 120, 180, 240, 300, 360]))
    assert cache.size == 5 and cache.request_count() == 3
    # same last bar, forming candle changes in place
    cache.update(rates([300, 360, 420]))
    assert cache.last_bar_time == 420 and cache.size == 5
    assert list(cache.data["time"]) == [120, 180, 240, 300, 360, 420][-5:]
    # big gap forces a full refetch
    assert not cache.update(rates([4000, 4060, 4120]))
    assert cache.request_count() == 5
