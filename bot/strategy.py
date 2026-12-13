"""Momentum / trend scoring strategy.

Each component votes in [-1, 1]; the weighted sum is the signed score. Direction is the
sign of the score and confidence is its magnitude (0..1). Unlike the original strategy,
which needed a moving-average cross on the very last bar, trend *state* contributes
continuously (a fresh cross only adds a bonus), so signals appear whenever indicators
broadly agree rather than once every few hours.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import indicators as ind

MIN_BARS = 60

WEIGHTS = {
    "trend": 0.20,
    "price": 0.10,
    "macd": 0.20,
    "rsi": 0.15,
    "stoch": 0.10,
    "adx": 0.15,
    "candle": 0.10,
}


@dataclass(frozen=True)
class Signal:
    direction: Optional[str]  # "BUY", "SELL" or None
    confidence: float
    atr: float
    score: float
    details: dict
    exit_long: bool = False  # trend strategy: the last closed bar says to close longs / shorts
    exit_short: bool = False


def _clip(x: float) -> float:
    return float(max(-1.0, min(1.0, x)))


def analyze(open_, high, low, close) -> Optional[Signal]:
    if len(close) < MIN_BARS:
        return None

    ema_fast = ind.ema(close, 9)
    ema_slow = ind.ema(close, 21)
    rsi = ind.rsi(close)
    _, _, hist = ind.macd(close)
    k, d = ind.stochastic(high, low, close)
    adx, plus_di, minus_di = ind.adx(high, low, close)
    atr = ind.atr(high, low, close)

    last_atr = atr[-1]
    if not np.isfinite(last_atr) or last_atr <= 0:
        return None

    # Trend: EMA state, plus a bonus when the cross happened within the last 3 bars.
    trend = 1.0 if ema_fast[-1] > ema_slow[-1] else -1.0
    gap = ema_fast - ema_slow
    crossed = np.any(np.sign(gap[-4:-1]) != np.sign(gap[-1])) if len(gap) >= 4 else False
    trend_score = _clip(trend * (0.7 + (0.3 if crossed else 0.0)))

    price_score = 1.0 if close[-1] > ema_fast[-1] else -1.0

    macd_score = 0.0
    if np.isfinite(hist[-1]):
        macd_score = 1.0 if hist[-1] > 0 else -1.0
        if abs(hist[-1]) < abs(hist[-2]):  # momentum fading
            macd_score *= 0.5

    # RSI momentum, damped (not flipped) toward neutral in overbought/oversold extremes so we don't chase.
    rsi_now = rsi[-1]
    rsi_score = _clip((rsi_now - 50.0) / 15.0)
    if rsi_now > 75:
        rsi_score *= max(0.0, 1.0 - (rsi_now - 75.0) / 15.0)
    elif rsi_now < 25:
        rsi_score *= max(0.0, 1.0 - (25.0 - rsi_now) / 15.0)

    stoch_score = 0.0
    if np.isfinite(k[-1]):
        if k[-1] > d[-1] and k[-1] < 80:
            stoch_score = 1.0
        elif k[-1] < d[-1] and k[-1] > 20:
            stoch_score = -1.0

    adx_score = 0.0
    if np.isfinite(adx[-1]) and adx[-1] > 20:
        direction = 1.0 if plus_di[-1] > minus_di[-1] else -1.0
        adx_score = direction * _clip((adx[-1] - 15.0) / 20.0)

    prev_body = close[-2] - open_[-2]
    cur_body = close[-1] - open_[-1]
    candle_score = (np.sign(prev_body) + np.sign(cur_body)) / 2.0

    parts = {
        "trend": trend_score, "price": price_score, "macd": macd_score, "rsi": rsi_score,
        "stoch": stoch_score, "adx": adx_score, "candle": float(candle_score),
    }
    score = sum(WEIGHTS[name] * value for name, value in parts.items())
    direction = "BUY" if score > 0 else "SELL" if score < 0 else None
    return Signal(direction, abs(score), float(last_atr), float(score), parts)
