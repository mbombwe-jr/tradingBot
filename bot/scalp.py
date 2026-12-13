"""M5 mean-reversion scalper (XAUUSD).

Fade a closed bar that closes more than `z` standard deviations from its 20-bar mean (Bollinger 20) while RSI(2) is
extreme and ADX < `adx_max` (no strong trend), only during `hours` (UTC server time, the liquid London/NY session).
Exit when price closes back at the mean, after `MAX_BARS` bars, or at the 2.5 x ATR stop (set by the engine).

Evidence (tools/research, gold M5, 1 year): +0.05R train, +0.01R validation, +0.02R on a held-out last quarter (n=323,
t=0.4), i.e. about break-even after spread, not a proven edge. On FX pairs every variant lost money. Opt-in only.
"""
from typing import Optional, Tuple

import numpy as np

from . import indicators as ind
from .strategy import Signal

MIN_BARS = 120
MAX_BARS = 15
Z = 2.0
ADX_MAX = 30.0
RSI_EXTREME = 10.0


def analyze_scalp(time_, open_, high, low, close, hours: Tuple[int, int] = (7, 17), z: float = Z,
                  adx_max: float = ADX_MAX) -> Optional[Signal]:
    # Drop the still-forming bar: only closed bars may produce a signal.
    time_, high, low, close = time_[:-1], high[:-1], low[:-1], close[:-1]
    if len(close) < MIN_BARS - 1:
        return None
    atr = ind.atr(high, low, close)[-1]
    adx = ind.adx(high, low, close)[0][-1]
    if not np.isfinite(atr) or atr <= 0:
        return None

    mean = close[-20:].mean()
    sd = close[-20:].std()
    last = close[-1]
    r2 = ind.rsi(close, 2)[-1]
    hour = int(time_[-1] // 3600) % 24
    in_session = hours[0] <= hour < hours[1]
    calm = np.isfinite(adx) and adx < adx_max

    direction = None
    if sd > 0 and in_session and calm:
        zscore = (last - mean) / sd
        if zscore < -z and r2 < RSI_EXTREME:
            direction = "BUY"
        elif zscore > z and r2 > 100 - RSI_EXTREME:
            direction = "SELL"

    return Signal(
        direction=direction,
        confidence=1.0 if direction else 0.0,
        atr=float(atr),
        score={"BUY": 1.0, "SELL": -1.0}.get(direction, 0.0),
        details={"mean": float(mean), "sd": float(sd), "rsi2": float(r2), "adx": float(adx), "hour": hour},
        exit_long=bool(last >= mean),
        exit_short=bool(last <= mean),
    )
