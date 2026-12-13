"""Vectorised indicators on numpy arrays. Every function returns an array aligned with its input."""
import numpy as np


def ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def wilder(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder's smoothing (RMA); the first `period` values are NaN."""
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return out
    out[period - 1] = np.nanmean(values[:period])
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def sma(values: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return out
    csum = np.cumsum(np.insert(values, 0, 0.0))
    out[period - 1:] = (csum[period:] - csum[:-period]) / period
    return out


def true_range(high, low, close) -> np.ndarray:
    prev_close = np.concatenate(([close[0]], close[:-1]))
    return np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])


def atr(high, low, close, period: int = 14) -> np.ndarray:
    return wilder(true_range(high, low, close), period)


def rsi(close, period: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    avg_gain = wilder(np.where(delta > 0, delta, 0.0), period)
    avg_loss = wilder(np.where(delta < 0, -delta, 0.0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100.0 - 100.0 / (1.0 + rs)
    out[(avg_loss == 0) & (avg_gain > 0)] = 100.0
    out[(avg_loss == 0) & (avg_gain == 0)] = 50.0
    return out


def macd(close, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def stochastic(high, low, close, k_period: int = 14, d_period: int = 3):
    n = len(close)
    k = np.full(n, np.nan)
    if n >= k_period:
        windows_hi = np.lib.stride_tricks.sliding_window_view(high, k_period).max(axis=1)
        windows_lo = np.lib.stride_tricks.sliding_window_view(low, k_period).min(axis=1)
        span = windows_hi - windows_lo
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(span > 0, (close[k_period - 1:] - windows_lo) / span * 100.0, 50.0)
        k[k_period - 1:] = raw
    return k, sma(np.nan_to_num(k, nan=50.0), d_period)


def adx(high, low, close, period: int = 14):
    """Wilder ADX with +DI / -DI."""
    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr_ = atr(high, low, close, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * wilder(plus_dm, period) / atr_
        minus_di = 100.0 * wilder(minus_dm, period) / atr_
        dx = 100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    dx = np.nan_to_num(dx, nan=0.0)
    return wilder(dx, period), plus_di, minus_di
