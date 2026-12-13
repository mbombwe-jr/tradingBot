"""Donchian breakout trend-following, meant for H4 bars.

Entry: the last *closed* bar closes beyond the highest high / lowest low of the `entry_bars` bars before it,
in the direction of the EMA(200) trend. Exit: a close beyond the `exit_bars` channel on the other side (the
engine adds a hard `stop_atr` x ATR stop and no take-profit). This is the rule set evaluated in tools/research;
on 8 years of H4 data it was the only family that stayed positive out-of-sample after real spreads, and the
edge is small (see README), so treat it as "less bad than the score strategy", not as a proven profit source.
"""
from typing import Optional

import numpy as np

from . import indicators as ind
from .strategy import Signal

EMA_PERIOD = 200
MIN_BARS = EMA_PERIOD + 50


def analyze_trend(open_, high, low, close, entry_bars: int = 30, exit_bars: int = 10) -> Optional[Signal]:
    # The last element is the still-forming bar; only closed bars may produce a breakout.
    high, low, close = high[:-1], low[:-1], close[:-1]
    if len(close) < max(MIN_BARS - 1, entry_bars + 2):
        return None

    atr = ind.atr(high, low, close)[-1]
    if not np.isfinite(atr) or atr <= 0:
        return None
    trend_ma = ind.ema(close, EMA_PERIOD)[-1]
    last = close[-1]

    up_level = high[-entry_bars - 1:-1].max()
    dn_level = low[-entry_bars - 1:-1].min()
    exit_up = high[-exit_bars - 1:-1].max()
    exit_dn = low[-exit_bars - 1:-1].min()

    direction = None
    if last > up_level and last > trend_ma:
        direction = "BUY"
    elif last < dn_level and last < trend_ma:
        direction = "SELL"

    return Signal(
        direction=direction,
        confidence=1.0 if direction else 0.0,
        atr=float(atr),
        score={"BUY": 1.0, "SELL": -1.0}.get(direction, 0.0),
        details={"up": float(up_level), "down": float(dn_level), "ema200": float(trend_ma)},
        exit_long=bool(last < exit_dn),
        exit_short=bool(last > exit_up),
    )
