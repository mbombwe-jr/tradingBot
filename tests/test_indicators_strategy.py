import numpy as np

from bot import indicators as ind
from bot.strategy import analyze


def series(n=200, drift=0.0001, noise=0.0002, seed=1):
    rng = np.random.default_rng(seed)
    close = 1.1 + np.cumsum(drift + rng.normal(0, noise, n))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + abs(rng.normal(0, noise / 2, n))
    low = np.minimum(open_, close) - abs(rng.normal(0, noise / 2, n))
    return open_, high, low, close


def test_rsi_bounds_and_extremes():
    up = np.linspace(1, 2, 100)
    assert ind.rsi(up)[-1] == 100.0
    assert ind.rsi(up[::-1].copy())[-1] < 1.0
    r = ind.rsi(series()[3])
    assert np.nanmin(r) >= 0 and np.nanmax(r) <= 100


def test_ema_matches_reference():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    alpha = 2 / 4
    expected = [1.0]
    for v in x[1:]:
        expected.append(alpha * v + (1 - alpha) * expected[-1])
    assert np.allclose(ind.ema(x, 3), expected)


def test_adx_high_in_trend_low_in_range():
    _, h, l, c = series(300, drift=0.0005, noise=0.00005)
    adx_trend, plus, minus = ind.adx(h, l, c)
    assert adx_trend[-1] > 40 and plus[-1] > minus[-1]
    _, h, l, c = series(300, drift=0.0, noise=0.0003)
    assert ind.adx(h, l, c)[0][-1] < 40


def test_stochastic_range():
    _, h, l, c = series()
    k, d = ind.stochastic(h, l, c)
    assert np.nanmin(k) >= 0 and np.nanmax(k) <= 100


def test_strategy_direction_follows_trend():
    up = analyze(*series(200, drift=0.0003, noise=0.00003))
    down = analyze(*series(200, drift=-0.0003, noise=0.00003))
    assert up.direction == "BUY" and down.direction == "SELL"
    assert up.score > 0 > down.score
    assert up.details["trend"] > 0 > down.details["trend"]
    assert up.atr > 0


def test_strategy_needs_history():
    assert analyze(*(a[:20] for a in series())) is None
