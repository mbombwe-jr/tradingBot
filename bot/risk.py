import math
from dataclasses import dataclass
from typing import Optional

from .config import SymbolConfig


@dataclass(frozen=True)
class SymbolSpec:
    name: str
    point: float
    digits: int
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level: int
    filling_mode: int
    trade_mode: int

    @classmethod
    def from_info(cls, name: str, info: dict) -> "SymbolSpec":
        point = info["point"]
        return cls(
            name=name,
            point=point,
            digits=info["digits"],
            tick_size=info.get("trade_tick_size") or point,
            tick_value=info.get("trade_tick_value") or 0.0,
            volume_min=info["volume_min"],
            volume_max=info["volume_max"],
            volume_step=info["volume_step"] or info["volume_min"],
            stops_level=info.get("trade_stops_level", 0),
            filling_mode=info.get("filling_mode", 0),
            trade_mode=info.get("trade_mode", 4),
        )


def normalize_volume(volume: float, spec: SymbolSpec) -> float:
    steps = math.floor(volume / spec.volume_step + 1e-9)
    value = steps * spec.volume_step
    value = max(spec.volume_min, min(spec.volume_max, value))
    return round(value, 8)


def stop_distances(atr: float, spec: SymbolSpec, cfg: SymbolConfig, spread: float) -> tuple:
    """(sl_distance, tp_distance) in price units."""
    sl = max(atr * cfg.sl_atr_mult, cfg.min_sl_points * spec.point)
    sl = max(sl, spec.stops_level * spec.point + spread + spec.point)
    return sl, sl * cfg.tp_rr


def loss_per_lot(sl_distance: float, spec: SymbolSpec) -> float:
    return sl_distance / spec.tick_size * spec.tick_value if spec.tick_size > 0 else 0.0


def min_lot_risk(sl_distance: float, spec: SymbolSpec, balance: float) -> float:
    """Fraction of the balance lost if the stop is hit with the smallest tradable lot."""
    return spec.volume_min * loss_per_lot(sl_distance, spec) / balance if balance > 0 else float("inf")


def fit_stop_to_balance(sl_distance: float, atr: float, spec: SymbolSpec, cfg: SymbolConfig, balance: float) -> float:
    """Stop distance the account can afford at the minimum lot, or 0.0 when the trade should be skipped.

    A 0.01 lot of XAUUSD loses $1 per $1 move, so a 2.5 x ATR stop on M5 is about 12% of a $100 balance. When
    `cfg.min_stop_atr` is set, the stop is tightened to the distance that risks `max_risk_at_min_lot` of the balance,
    as long as that is still at least `min_stop_atr` ATRs; in more volatile conditions the trade is skipped.
    """
    per_unit = loss_per_lot(1.0, spec) * spec.volume_min  # account currency lost per 1.0 of price at the minimum lot
    if cfg.min_stop_atr <= 0 or per_unit <= 0 or balance <= 0:
        return sl_distance
    affordable = cfg.max_risk_at_min_lot * balance / per_unit
    if affordable >= sl_distance:
        return sl_distance
    affordable = math.floor(affordable / spec.point + 1e-9) * spec.point
    return affordable if affordable >= cfg.min_stop_atr * atr else 0.0


def calculate_lot(
    confidence: float,
    sl_distance: float,
    spec: SymbolSpec,
    cfg: SymbolConfig,
    balance: float,
    free_margin: float,
    margin_level: float,
    min_balance: float,
    min_free_margin: float,
) -> float:
    """Risk-based position size. Returns 0.0 when trading should not happen."""
    if free_margin < min_free_margin or balance < min_balance:
        return 0.0
    if spec.tick_value <= 0 or spec.tick_size <= 0:
        return cfg.base_lot

    if cfg.fixed_risk > 0:
        risk_amount, floor = cfg.fixed_risk * balance, spec.volume_min
    else:
        threshold = cfg.confidence_threshold
        scale = (confidence - threshold) / (1 - threshold) if threshold < 1 else 1.0
        risk_factor = 0.5 + max(0.0, min(1.0, scale)) * 1.5
        risk_amount, floor = min(0.01 * balance * risk_factor, cfg.max_risk_per_trade * balance), cfg.base_lot

    per_lot = loss_per_lot(sl_distance, spec)
    lot = risk_amount / per_lot if per_lot > 0 else cfg.base_lot

    if margin_level > 500 or margin_level == 0:  # 0 means no open positions
        pass
    elif margin_level > 200:
        lot *= 0.5
    elif margin_level > 100:
        lot *= 0.2
    else:
        return 0.0

    lot = normalize_volume(max(min(lot, cfg.max_lot), floor), spec)
    # Hard cap: the minimum lot (or the legacy floor) can risk far more than intended on a small account.
    # On XAUUSD a 0.01 lot loses $1 per $1 move, so an H4 stop would be a large share of a $100 balance.
    budget = cfg.max_risk_at_min_lot * balance
    if per_lot > 0 and lot * per_lot > budget * (1 + 1e-9):
        affordable = math.floor(budget / per_lot / spec.volume_step + 1e-9) * spec.volume_step
        if affordable < spec.volume_min:
            return 0.0
        lot = round(affordable, 8)
    return lot


def fit_to_margin(lot: float, margin_per_lot: Optional[float], free_margin: float, spec: SymbolSpec, headroom: float = 0.5) -> float:
    """Shrink the lot so the required margin uses at most `headroom` of free margin; 0.0 if it cannot fit."""
    if not margin_per_lot or margin_per_lot <= 0:
        return lot
    allowed = free_margin * headroom / margin_per_lot
    if allowed >= lot:
        return lot
    fitted = math.floor(allowed / spec.volume_step + 1e-9) * spec.volume_step
    return 0.0 if fitted < spec.volume_min else round(fitted, 8)
