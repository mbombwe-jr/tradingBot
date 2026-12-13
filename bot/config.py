import json
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


TIMEFRAMES = {
    "M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5, "M10": 10, "M15": 15, "M30": 30,
    "H1": 16385, "H4": 16388, "D1": 16408,
}
TIMEFRAME_SECONDS = {
    "M1": 60, "M2": 120, "M3": 180, "M4": 240, "M5": 300, "M10": 600, "M15": 900,
    "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400,
}

STRATEGIES = ("trend", "score", "scalp")
# score = the frequent M5 indicator-score scalper (many trades a day; it lost after spreads in every backtest).
# scalp = selective M5 gold mean reversion (2-3 trades a day, about break-even). trend = H4 breakout (few trades).
DEFAULT_STRATEGY = "score"


@dataclass(frozen=True)
class SymbolConfig:
    name: str
    confidence_threshold: float
    base_lot: float
    max_lot: float
    max_open_trades: int
    max_trades_per_day: int
    max_risk_per_trade: float
    min_sl_points: float
    sl_atr_mult: float
    tp_rr: float
    trail_atr_mult: float
    max_spread_sl_fraction: float
    entry_cooldown: float
    fixed_risk: float = 0.0  # fraction of balance risked per trade; 0 = legacy confidence-scaled sizing
    max_risk_at_min_lot: float = 0.05  # skip a trade if even the minimum lot would risk more than this of the balance
    # > 0: instead of skipping, tighten the stop until the minimum lot fits max_risk_at_min_lot, but never below this
    # many ATRs (a stop inside one bar's noise is not a stop). 0 keeps the plain skip.
    min_stop_atr: float = 0.0
    # Profit protection for the score strategy, in units of R = the trade's initial stop distance (0 disables each):
    lock_at_r: float = 0.0        # once the trade has been this far in profit ...
    lock_giveback_r: float = 0.5  # ... the stop follows this far behind the best price reached
    reversal_min_r: float = 0.0   # once the trade has been this far in profit, close it when a closed bar's
    reversal_score: float = 0.2   # score no longer supports it (direction x score <= this)


@dataclass(frozen=True)
class Config:
    bridge_url: str
    bridge_token: str
    symbols: List[SymbolConfig]
    timeframe: str
    bars: int
    poll_interval: float
    min_account_balance: float
    min_free_margin: float
    magic: int
    deviation: int
    dry_run: bool
    reverse_on_opposite: bool
    stale_tick_seconds: float
    news_enabled: bool
    news_refresh: float
    news_max_age_hours: float
    news_feeds: List[str] = field(default_factory=list)
    strategy: str = DEFAULT_STRATEGY
    trend_entry_bars: int = 30
    trend_exit_bars: int = 10
    entry_window: float = 1800.0  # closed-bar strategies: seconds after a bar opens during which its signal may still be entered
    scalp_hours: tuple = (7, 17)  # scalp: UTC (server) hours in which entries are allowed
    max_hold_bars: int = 0  # close a position after this many bars (0 = never); scalp uses it as a time stop
    log_level: str = "INFO"
    heartbeat_file: str = "/tmp/bot.heartbeat"
    status_interval: float = 60.0

    @property
    def timeframe_code(self) -> int:
        return TIMEFRAMES[self.timeframe]

    @property
    def timeframe_seconds(self) -> int:
        return TIMEFRAME_SECONDS[self.timeframe]


# Per-symbol overrides, e.g. {"GBPUSDm": {"confidence_threshold": 0.6}} (also settable via SYMBOL_OVERRIDES).
# One minimum lot of gold or bitcoin already risks 2-5% of a $100 balance, so they start from 0.01 and stack at most 2.
DEFAULT_OVERRIDES: Dict[str, dict] = {
    "XAUUSDm": {"base_lot": 0.01, "max_open_trades": 2},
    "BTCUSDm": {"base_lot": 0.01, "max_open_trades": 2},
}
DEFAULT_SYMBOLS = "EURUSDm,GBPUSDm,AUDJPYm,EURCADm,XAUUSDm"
SCORE_SYMBOLS = DEFAULT_SYMBOLS + ",BTCUSDm"
SCALP_SYMBOLS = "XAUUSDm"  # every FX scalping variant lost money in backtests; see tools/research



def load_config() -> Config:
    strategy = _env("STRATEGY", DEFAULT_STRATEGY).lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported STRATEGY {strategy!r}; choose from {list(STRATEGIES)}")
    trend = strategy == "trend"
    scalp = strategy == "scalp"
    closed_bar = trend or scalp
    # The trend strategy was only validated with its own stop / exit rules (see tools/research), so the
    # score-strategy knobs (SL_ATR_MULT, TP_RR, TRAIL_ATR_MULT) are deliberately not applied to it.
    base = SymbolConfig(
        name="",
        confidence_threshold=_float("CONFIDENCE_THRESHOLD", 0.7),
        base_lot=_float("BASE_LOT_SIZE", 0.02),
        max_lot=_float("MAX_LOT_SIZE", 0.1),
        max_open_trades=_int("MAX_OPEN_TRADES", 10),
        max_trades_per_day=_int("MAX_TRADES_PER_DAY", 50),
        max_risk_per_trade=_float("MAX_RISK_PER_TRADE", 0.02),
        min_sl_points=_float("MIN_SL_POINTS", 80),
        sl_atr_mult=_float("SCALP_STOP_ATR", 2.5) if scalp else _float("TREND_STOP_ATR", 2.0) if trend else _float("SL_ATR_MULT", 1.5),
        tp_rr=0.0 if closed_bar else _float("TP_RR", 3.0),
        trail_atr_mult=0.0 if closed_bar else _float("TRAIL_ATR_MULT", 2.0),
        max_spread_sl_fraction=_float("MAX_SPREAD_SL_FRACTION", 0.10 if scalp else 0.3),
        entry_cooldown=_float("ENTRY_COOLDOWN", 30),
        fixed_risk=_float("RISK_PER_TRADE", 0.01) if closed_bar else 0.0,
        max_risk_at_min_lot=_float("MAX_RISK_AT_MIN_LOT", 0.05),
        min_stop_atr=_float("SCALP_MIN_STOP_ATR", 1.0) if scalp else 0.0,
        lock_at_r=0.0 if closed_bar else _float("PROFIT_LOCK_AT_R", 0.75),
        lock_giveback_r=_float("PROFIT_LOCK_GIVEBACK_R", 0.5),
        reversal_min_r=0.0 if closed_bar else _float("REVERSAL_EXIT_MIN_R", 0.5),
        reversal_score=_float("REVERSAL_EXIT_SCORE", 0.2),
    )
    overrides: Dict[str, dict] = dict(DEFAULT_OVERRIDES)
    if os.getenv("SYMBOL_OVERRIDES"):
        overrides = json.loads(os.environ["SYMBOL_OVERRIDES"])

    names = [s.strip() for s in _env("SYMBOLS", SCALP_SYMBOLS if scalp else DEFAULT_SYMBOLS if trend else SCORE_SYMBOLS).split(",") if s.strip()]
    symbols = [replace(base, name=n, **overrides.get(n, {})) for n in names]

    timeframe = _env("TIMEFRAME", "H4" if trend else "M5").upper()
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported TIMEFRAME {timeframe!r}; choose from {sorted(TIMEFRAMES)}")

    feeds = [f.strip() for f in _env("NEWS_FEEDS", "").split(",") if f.strip()]

    return Config(
        bridge_url=_env("BRIDGE_URL", "http://mt5:8001").rstrip("/"),
        bridge_token=_env("BRIDGE_TOKEN", ""),
        symbols=symbols,
        timeframe=timeframe,
        bars=_int("BARS", 600 if trend else 300),
        poll_interval=_float("POLL_INTERVAL", 1.0),
        min_account_balance=_float("MIN_ACCOUNT_BALANCE", 20.0),
        min_free_margin=_float("MIN_FREE_MARGIN", 5.0),
        magic=_int("MAGIC_NUMBER", 234000),
        deviation=_int("DEVIATION", 10),
        dry_run=_bool("DRY_RUN", False),
        reverse_on_opposite=_bool("REVERSE_ON_OPPOSITE", True),
        stale_tick_seconds=_float("STALE_TICK_SECONDS", 120),
        news_enabled=_bool("NEWS_ENABLED", True),
        news_refresh=_float("NEWS_REFRESH", 180),
        news_max_age_hours=_float("NEWS_MAX_AGE_HOURS", 24),
        news_feeds=feeds,
        strategy=strategy,
        trend_entry_bars=_int("TREND_ENTRY_BARS", 30),
        trend_exit_bars=_int("TREND_EXIT_BARS", 10),
        entry_window=_float("ENTRY_WINDOW", 45 if scalp else 1800),
        scalp_hours=(_int("SCALP_START_HOUR", 7), _int("SCALP_END_HOUR", 17)),
        max_hold_bars=_int("SCALP_MAX_BARS", 15) if scalp else 0,
        log_level=_env("LOG_LEVEL", "INFO").upper(),
    )
