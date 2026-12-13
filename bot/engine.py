"""Trading engine: one poll loop drives every symbol.

Each poll costs a single batched bridge request (account, positions, tick and bar update for
all symbols). Signals are computed only when a symbol's latest bar changed, and orders for
different symbols are sent concurrently.
"""
import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from . import mt5_client as m
from .config import Config, SymbolConfig
from .market import BarCache
from .news import NewsService
from .risk import SymbolSpec, calculate_lot, fit_stop_to_balance, fit_to_margin, min_lot_risk, normalize_volume, stop_distances
from .strategy import Signal, analyze
from .scalp import MIN_BARS as SCALP_MIN_BARS, analyze_scalp
from .trend import MIN_BARS as TREND_MIN_BARS, analyze_trend

CLOSED_BAR_STRATEGIES = ("trend", "scalp")  # signals come from closed bars only, with channel / mean exits

log = logging.getLogger("engine")

SPEC_REFRESH_SECONDS = 300
MODIFY_MIN_INTERVAL = 5.0
NEWS_OPPOSE_LEVEL = 0.2
R_TAG = re.compile(r"\bR(\d+)\b")  # initial stop distance in points, written into the order comment
LEGACY_TP_RR = 1.5  # positions opened before the R tag existed had their take-profit at 1.5 R


@dataclass
class SymbolState:
    cfg: SymbolConfig
    cache: BarCache
    spec: Optional[SymbolSpec] = None
    signal: Optional[Signal] = None
    signal_key: tuple = ()
    last_attempt: float = 0.0
    last_entry_bar: tuple = ()
    trades_today: int = 0
    tick_msc: int = 0
    tick_changed_at: float = 0.0
    last_skip: str = ""
    last_modify: Dict[int, float] = field(default_factory=dict)
    best: Dict[int, float] = field(default_factory=dict)  # ticket -> largest open profit seen, in price units
    reversal_checked: Dict[int, int] = field(default_factory=dict)  # ticket -> closed bar it was last judged on
    closed_score: Optional[float] = None  # score of the last *closed* bar (the live score includes the forming bar)
    closed_bar_time: int = 0


def _utc_day(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%d")


class TradingEngine:
    def __init__(self, cfg: Config, client: m.MT5Client, news: Optional[NewsService] = None):
        self.cfg = cfg
        self.client = client
        self.news = news
        self.states: Dict[str, SymbolState] = {}
        for sc in cfg.symbols:
            st = SymbolState(sc, BarCache(cfg.bars, cfg.timeframe_seconds))
            st.tick_changed_at = time.monotonic() - cfg.stale_tick_seconds - 1  # stale until proven live
            self.states[sc.name] = st
        self.ready = False
        self.started_at = time.time()
        self.day = _utc_day()
        self.spec_loaded_at = 0.0
        self.last_status = 0.0
        self.last_wait_log = 0.0
        self.running = True

    # ------------------------------------------------------------------ setup

    async def _initialise(self) -> bool:
        names = list(self.states)
        calls = [m.call("symbol_select", n, True) for n in names] + [m.call("symbol_info", n) for n in names]
        _, res = await self.client.batch(calls)
        selected, infos = res[: len(names)], res[len(names):]
        for name, ok, info in zip(names, selected, infos):
            if not ok or not info:
                log.error("symbol %s unavailable on this account (check the broker suffix, e.g. EURUSDm)", name)
                return False
            self.states[name].spec = SymbolSpec.from_info(name, info)
        self.spec_loaded_at = time.monotonic()
        await self._count_trades_today()
        return True

    async def _refresh_specs(self) -> None:
        names = list(self.states)
        _, res = await self.client.batch([m.call("symbol_info", n) for n in names])
        for name, info in zip(names, res):
            if info:
                self.states[name].spec = SymbolSpec.from_info(name, info)
        self.spec_loaded_at = time.monotonic()

    async def _count_trades_today(self) -> None:
        now = time.time()
        start = now - now % 86400
        _, res = await self.client.batch([m.call("history_deals_get", m.dt(start), m.dt(now + 86400))])
        for st in self.states.values():
            st.trades_today = 0
        for deal in res[0] or []:
            st = self.states.get(deal.get("symbol"))
            if st and deal.get("magic") == self.cfg.magic and deal.get("entry") == m.DEAL_ENTRY_IN:
                st.trades_today += 1
        log.info("trades opened today: %s", {n: s.trades_today for n, s in self.states.items()})

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        log.info(
            "starting: strategy=%s, %d symbols %s, %s bars, poll %.1fs, dry_run=%s",
            self.cfg.strategy, len(self.states), list(self.states), self.cfg.timeframe, self.cfg.poll_interval,
            self.cfg.dry_run,
        )
        if self.cfg.strategy == "trend" and self.cfg.timeframe != "H4":
            log.warning("the trend strategy was only validated on H4 bars; TIMEFRAME=%s is untested", self.cfg.timeframe)
        if self.cfg.strategy == "scalp":
            if self.cfg.timeframe != "M5":
                log.warning("the scalp strategy was only validated on M5 bars; TIMEFRAME=%s is untested", self.cfg.timeframe)
            others = [n for n in self.states if not n.upper().startswith("XAU")]
            if others:
                log.warning("the scalp strategy lost money in every FX backtest; only XAUUSD was ~break-even (%s)", others)
        backoff = 1.0
        while self.running:
            started = time.monotonic()
            try:
                await self.tick()
                backoff = 1.0
            except m.BridgeError as exc:
                self.ready = False
                log.warning("%s; retrying in %.0fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2)
            except Exception:  # noqa: BLE001 - keep the loop alive, never die on one bad poll
                log.exception("unexpected error in poll")
                await asyncio.sleep(2.0)
            self._heartbeat()
            await asyncio.sleep(max(0.0, self.cfg.poll_interval - (time.monotonic() - started)))

    def stop(self) -> None:
        self.running = False

    def _heartbeat(self) -> None:
        try:
            with open(self.cfg.heartbeat_file, "w") as fh:
                fh.write(str(time.time()))
        except OSError:
            pass

    async def tick(self) -> None:
        names = list(self.states)
        calls = [m.call("account_info"), m.call("positions_get")]
        for n in names:
            calls.append(m.call("symbol_info_tick", n))
            calls.append(m.call("copy_rates_from_pos", n, self.cfg.timeframe_code, 0, self.states[n].cache.request_count()))
        connected, res = await self.client.batch(calls)

        account = res[0]
        if not connected or not account or (account.get("balance", 0) <= 0 and account.get("leverage", 0) == 0):
            self.ready = False
            self._log_waiting()
            return

        if not self.ready:
            if not await self._initialise():
                await asyncio.sleep(10)
                return
            self.ready = True
            log.info("connected: account %s on %s, balance %.2f %s, margin mode %s",
                     account["login"], account["server"], account["balance"], account["currency"], account["margin_mode"])
            if self.cfg.strategy == "scalp" and account.get("trade_mode") == m.ACCOUNT_TRADE_MODE_REAL:
                log.warning("REAL account: the scalp strategy has no proven edge (break-even in backtests on demo spreads, "
                            "which do not widen at news like real ones). Consider DRY_RUN=true or a demo account.")
            return  # first real poll next iteration, so bar caches request full history with specs known

        today = _utc_day()
        if today != self.day:
            self.day = today
            for st in self.states.values():
                st.trades_today = 0

        positions = res[1] or []
        ours = [p for p in positions if p.get("magic") == self.cfg.magic]
        orders = []
        for i, name in enumerate(names):
            tick, rates = res[2 + 2 * i], res[3 + 2 * i]
            st = self.states[name]
            if st.cache.update(rates) or st.signal is None:
                self._refresh_signal(st)
            if tick:
                self._track_tick(st, tick)
                orders.append((name, self._decide(st, tick, account, [p for p in ours if p["symbol"] == name])))

        if time.monotonic() - self.spec_loaded_at > SPEC_REFRESH_SECONDS:
            await self._refresh_specs()

        await asyncio.gather(*(self._execute(name, acts) for name, acts in orders if acts))
        self._maybe_status(account, ours)

    def _log_waiting(self) -> None:
        if time.monotonic() - self.last_wait_log > 30:
            self.last_wait_log = time.monotonic()
            log.warning("MT5 terminal is not connected to the broker yet (check the VNC UI / credentials); not trading")

    # ------------------------------------------------------------------ signals

    def _refresh_signal(self, st: SymbolState) -> None:
        strategy = self.cfg.strategy
        closed = strategy in CLOSED_BAR_STRATEGIES
        min_bars = {"trend": TREND_MIN_BARS, "scalp": SCALP_MIN_BARS}.get(strategy, 60)
        if st.cache.size < min_bars:
            return
        if not closed and st.cfg.reversal_min_r > 0 and st.cache.last_bar_time != st.closed_bar_time:
            # Once per bar: the score of the bar that just closed, used by the reversal exit.
            o, h, l, c = st.cache.ohlc()
            done = analyze(o[:-1], h[:-1], l[:-1], c[:-1])
            st.closed_score = done.score if done else None
            st.closed_bar_time = st.cache.last_bar_time
        # Closed-bar signals only depend on closed bars, so they change once per bar, not per tick.
        key = (st.cache.last_bar_time,) if closed else (st.cache.last_bar_time, float(st.cache.data["close"][-1]))
        if key == st.signal_key:
            return
        st.signal_key = key
        o, h, l, c = st.cache.ohlc()
        if strategy == "trend":
            st.signal = analyze_trend(o, h, l, c, self.cfg.trend_entry_bars, self.cfg.trend_exit_bars)
        elif strategy == "scalp":
            st.signal = analyze_scalp(st.cache.data["time"], o, h, l, c, self.cfg.scalp_hours)
        else:
            st.signal = analyze(o, h, l, c)

    def _track_tick(self, st: SymbolState, tick: dict) -> None:
        msc = tick.get("time_msc", 0)
        if msc != st.tick_msc:
            if st.tick_msc:  # the first tick seen proves nothing: a closed market repeats its last quote
                st.tick_changed_at = time.monotonic()
            st.tick_msc = msc

    # ------------------------------------------------------------------ decisions

    def _skip(self, st: SymbolState, reason: str) -> List[dict]:
        st.last_skip = reason
        return []

    def _decide(self, st: SymbolState, tick: dict, account: dict, positions: List[dict]) -> List[dict]:
        """Return the actions ({'kind': 'modify'|'close'|'open', ...}) to run for this symbol."""
        cfg, spec, sig = st.cfg, st.spec, st.signal
        actions: List[dict] = []
        if spec is None or sig is None:
            return self._skip(st, "warming up")

        now = time.monotonic()
        closed_bar = self.cfg.strategy in CLOSED_BAR_STRATEGIES
        market_live = now - st.tick_changed_at <= self.cfg.stale_tick_seconds  # nothing can be modified while it is closed
        if market_live and positions and (cfg.trail_atr_mult > 0 or cfg.lock_at_r > 0 or cfg.reversal_min_r > 0):
            actions.extend(self._trailing_actions(st, tick, positions, now))
        if market_live and cfg.reversal_min_r > 0 and not closed_bar:
            actions.extend(self._reversal_exits(st, positions))
        if any(a["kind"] == "close" for a in actions):
            positions = [p for p in positions if not any(a["kind"] == "close" and a["position"] is p for a in actions)]
        if closed_bar:
            # Channel exit, evaluated on closed bars (the hard stop is already on the position).
            for p in positions:
                if (p["type"] == m.POSITION_TYPE_BUY and sig.exit_long) or (p["type"] == m.POSITION_TYPE_SELL and sig.exit_short):
                    actions.append({"kind": "close", "position": p, "comment": "bot trend exit"})
            if self.cfg.max_hold_bars:
                limit = self.cfg.max_hold_bars * self.cfg.timeframe_seconds
                for p in positions:
                    closing = any(a["position"] is p for a in actions if a["kind"] == "close")
                    if not closing and tick.get("time", 0) - p.get("time", tick.get("time", 0)) >= limit:
                        actions.append({"kind": "close", "position": p, "comment": "bot time exit"})
            positions = [p for p in positions if not any(a["kind"] == "close" and a["position"] is p for a in actions)]

        direction = sig.direction
        confidence = sig.confidence
        sentiment = 0.0 if closed_bar or not self.news else self.news.symbol_sentiment(cfg.name)  # news was not part of the closed-bar backtests
        if direction == "BUY" and sentiment < -NEWS_OPPOSE_LEVEL or direction == "SELL" and sentiment > NEWS_OPPOSE_LEVEL:
            confidence *= 0.5
        elif direction and abs(sentiment) > NEWS_OPPOSE_LEVEL:
            confidence = min(1.0, confidence * 1.1)

        if not direction or confidence < cfg.confidence_threshold:
            st.last_skip = f"no signal ({sig.score:+.2f})"
            return actions
        if spec.trade_mode != m.SYMBOL_TRADE_MODE_FULL:
            return actions + self._skip(st, "trading disabled for symbol")
        if now - st.tick_changed_at > self.cfg.stale_tick_seconds:
            return actions + self._skip(st, "stale ticks (market closed?)")
        if closed_bar and tick.get("time", 0) - st.cache.last_bar_time > self.cfg.entry_window:
            return actions + self._skip(st, f"{direction} breakout is stale (entry window passed)")
        if now - st.last_attempt < cfg.entry_cooldown:
            return actions + self._skip(st, "cooldown")
        bar_key = (st.cache.last_bar_time, direction)
        if bar_key == st.last_entry_bar:
            return actions + self._skip(st, "already entered on this bar")
        if st.trades_today >= cfg.max_trades_per_day:
            return actions + self._skip(st, "daily trade limit")
        if account["balance"] < self.cfg.min_account_balance or account["margin_free"] < self.cfg.min_free_margin:
            return actions + self._skip(st, "account below minimum balance / free margin")

        spread = tick["ask"] - tick["bid"]
        sl_dist, tp_dist = stop_distances(sig.atr, spec, cfg, spread)
        if cfg.min_stop_atr > 0:
            fitted = fit_stop_to_balance(sl_dist, sig.atr, spec, cfg, account["balance"])
            if fitted <= 0:
                return actions + self._skip(
                    st, f"too volatile for balance: a {cfg.min_stop_atr:g} ATR stop at the minimum lot risks "
                        f"{min_lot_risk(cfg.min_stop_atr * sig.atr, spec, account['balance']):.0%} (cap {cfg.max_risk_at_min_lot:.0%})")
            sl_dist, tp_dist = fitted, fitted * cfg.tp_rr
        if spread > sl_dist * cfg.max_spread_sl_fraction:
            return actions + self._skip(st, f"spread too wide ({spread / spec.point:.0f} pts)")

        want_type = m.POSITION_TYPE_BUY if direction == "BUY" else m.POSITION_TYPE_SELL
        same = [p for p in positions if p["type"] == want_type]
        opposite = [p for p in positions if p["type"] != want_type]
        netting = account.get("margin_mode") in (m.ACCOUNT_MARGIN_MODE_RETAIL_NETTING, m.ACCOUNT_MARGIN_MODE_EXCHANGE)

        if opposite and not self.cfg.reverse_on_opposite:
            return actions + self._skip(st, "opposite position open")
        if same and (netting or closed_bar):
            return actions + self._skip(st, "position already open (netting account)" if netting else "position already open (one trade per symbol)")
        if len(same) >= cfg.max_open_trades:
            return actions + self._skip(st, "max open trades")

        lot = calculate_lot(
            confidence, sl_dist, spec, cfg, account["balance"], account["margin_free"],
            account.get("margin_level", 0.0), self.cfg.min_account_balance, self.cfg.min_free_margin,
        )
        if lot <= 0:
            risk = min_lot_risk(sl_dist, spec, account["balance"])
            if risk > cfg.max_risk_at_min_lot:
                return actions + self._skip(
                    st, f"stop too wide for balance: min lot risks {risk:.0%} (cap {cfg.max_risk_at_min_lot:.0%})")
            return actions + self._skip(st, "insufficient margin")

        st.last_attempt = now
        st.last_skip = f"signal {direction} {confidence:.2f}"
        for p in opposite:
            actions.append({"kind": "close", "position": p})
        actions.append({
            "kind": "open", "direction": direction, "confidence": confidence, "lot": lot,
            "sl_dist": sl_dist, "tp_dist": tp_dist, "bar_key": bar_key, "tick": tick,
        })
        return actions

    def _initial_risk(self, p: dict, spec: SymbolSpec) -> float:
        """R: the stop distance the position was opened with (price units); 0.0 if unknown."""
        tag = R_TAG.search(p.get("comment") or "")
        if tag:
            return int(tag.group(1)) * spec.point
        if p.get("tp") and p.get("price_open"):
            return abs(p["tp"] - p["price_open"]) / LEGACY_TP_RR
        return 0.0

    def _best_profit(self, st: SymbolState, p: dict, price: float, spread: float) -> float:
        """Largest open profit this position has reached (price units), remembered per ticket."""
        buy = p["type"] == m.POSITION_TYPE_BUY
        entry = p["price_open"]
        ticket = p["ticket"]
        if ticket not in st.best:
            seen = 0.0
            data = st.cache.data
            if p.get("time", self.started_at) < self.started_at and data and "high" in data:
                # The position is older than this process: rebuild its best point from the bars after its entry bar.
                later = data["time"] > p["time"]
                if later.any():
                    seen = (data["high"][later].max() - entry) if buy else (entry - data["low"][later].min() - spread)
            st.best[ticket] = max(seen, 0.0)
        st.best[ticket] = max(st.best[ticket], (price - entry) if buy else (entry - price))
        return st.best[ticket]

    def _trailing_actions(self, st: SymbolState, tick: dict, positions: List[dict], now: float) -> List[dict]:
        """Stop management: the ATR trailing stop plus the profit lock (ratchet) once a trade is far enough in profit."""
        sig, spec, cfg = st.signal, st.spec, st.cfg
        out = []
        trail = max(sig.atr * cfg.trail_atr_mult, cfg.min_sl_points * spec.point) if cfg.trail_atr_mult > 0 else None
        step = max(sig.atr * 0.1, spec.point)
        min_gap = spec.stops_level * spec.point + spec.point
        spread = tick["ask"] - tick["bid"]
        for p in positions:
            buy = p["type"] == m.POSITION_TYPE_BUY
            sign = 1 if buy else -1
            price = tick["bid"] if buy else tick["ask"]
            targets = [price - sign * trail] if trail is not None else []
            lock_sl = None
            tracked = (cfg.lock_at_r > 0 or cfg.reversal_min_r > 0) and p.get("price_open")
            risk = self._initial_risk(p, spec) if tracked else 0.0
            if risk > 0:
                best = self._best_profit(st, p, price, spread)
                if cfg.lock_at_r > 0 and best >= cfg.lock_at_r * risk:
                    lock_sl = p["price_open"] + sign * (best - cfg.lock_giveback_r * risk)
                    targets.append(lock_sl)
            if not targets:
                continue
            new_sl = max(targets) if buy else min(targets)
            locked_in = p["sl"] != 0 and lock_sl is not None and sign * (p["sl"] - lock_sl) >= -step
            if lock_sl is not None and not locked_in and sign * (price - lock_sl) < min_gap:
                # Price is already back at the lock level and the stop is not there yet: take the profit now.
                out.append({"kind": "close", "position": p, "comment": "bot profit lock"})
                continue
            if now - st.last_modify.get(p["ticket"], 0.0) < MODIFY_MIN_INTERVAL:
                continue
            better = p["sl"] == 0 or sign * (new_sl - p["sl"]) > step
            valid = sign * (price - new_sl) >= min_gap
            if better and valid:
                st.last_modify[p["ticket"]] = now
                why = "profit lock" if lock_sl is not None and new_sl == lock_sl else "trailing stop"
                out.append({"kind": "modify", "position": p, "sl": round(float(new_sl), spec.digits), "why": why})
        if len(st.best) > len(positions) + 50:
            live = {p["ticket"] for p in positions}
            st.best = {k: v for k, v in st.best.items() if k in live}
            st.reversal_checked = {k: v for k, v in st.reversal_checked.items() if k in live}
        return out

    def _reversal_exits(self, st: SymbolState, positions: List[dict]) -> List[dict]:
        """Take the profit when the market turns: once a trade has been `reversal_min_r` R in profit, close it as soon
        as a closed bar's score no longer supports its direction. Judged once per closed bar."""
        cfg, spec = st.cfg, st.spec
        out = []
        if st.closed_score is None:
            return out
        for p in positions:
            ticket = p["ticket"]
            if st.reversal_checked.get(ticket) == st.closed_bar_time or not p.get("price_open"):
                continue
            st.reversal_checked[ticket] = st.closed_bar_time
            if p.get("time", 0) >= st.closed_bar_time:  # opened after that bar closed
                continue
            risk = self._initial_risk(p, spec)
            sign = 1 if p["type"] == m.POSITION_TYPE_BUY else -1
            if risk > 0 and st.best.get(ticket, 0.0) >= cfg.reversal_min_r * risk and sign * st.closed_score <= cfg.reversal_score:
                out.append({"kind": "close", "position": p, "comment": "bot reversal exit"})
        return out

    # ------------------------------------------------------------------ execution

    def _fill_modes(self, spec: SymbolSpec) -> List[int]:
        modes = []
        if spec.filling_mode & m.SYMBOL_FILLING_FOK:
            modes.append(m.ORDER_FILLING_FOK)
        if spec.filling_mode & m.SYMBOL_FILLING_IOC:
            modes.append(m.ORDER_FILLING_IOC)
        modes.append(m.ORDER_FILLING_RETURN)
        return modes

    async def _send(self, st: SymbolState, request: dict) -> Optional[dict]:
        """order_send with fallback over the filling modes the symbol supports."""
        if self.cfg.dry_run:
            log.info("[dry-run] %s", request)
            return {"retcode": m.RETCODE_DONE, "dry_run": True}
        result = None
        for mode in self._fill_modes(st.spec):
            request["type_filling"] = mode
            result = await self.client.one("order_send", **request)
            if result is None or result.get("retcode") != m.RETCODE_INVALID_FILL:
                break
        return result

    async def _execute(self, name: str, actions: List[dict]) -> None:
        st, cfg = self.states[name], self.states[name].cfg
        spec = st.spec
        try:
            for act in (a for a in actions if a["kind"] == "modify"):
                p = act["position"]
                res = await self._send(st, {
                    "action": m.TRADE_ACTION_SLTP, "symbol": name, "position": p["ticket"],
                    "sl": act["sl"], "tp": p["tp"], "magic": self.cfg.magic,
                })
                if not res or res.get("retcode") not in m.SUCCESS_RETCODES:
                    log.debug("%s trailing stop rejected: %s", name, res and res.get("comment"))
                else:
                    log.info("%s %s #%s -> %s", name, act.get("why", "trailing stop"), p["ticket"], act["sl"])

            for act in (a for a in actions if a["kind"] == "close"):
                if not await self._close(st, act["position"], act.get("comment", "bot reverse")):
                    return  # do not open the reversal if the old position is still there

            for act in (a for a in actions if a["kind"] == "open"):
                await self._open(st, act)
        except m.BridgeError as exc:
            log.warning("%s order flow interrupted: %s", name, exc)

    async def _close(self, st: SymbolState, pos: dict, comment: str = "bot reverse") -> bool:
        latest = await self.client.one("symbol_info_tick", st.cfg.name)
        if not latest:
            return False
        buy = pos["type"] == m.POSITION_TYPE_BUY
        res = await self._send(st, {
            "action": m.TRADE_ACTION_DEAL, "symbol": st.cfg.name, "position": pos["ticket"],
            "volume": pos["volume"], "type": m.ORDER_TYPE_SELL if buy else m.ORDER_TYPE_BUY,
            "price": latest["bid"] if buy else latest["ask"], "deviation": self.cfg.deviation,
            "magic": self.cfg.magic, "comment": comment, "type_time": m.ORDER_TIME_GTC,
        })
        ok = bool(res) and res.get("retcode") in m.SUCCESS_RETCODES
        log.info("%s close #%s %s (%s, open profit %+.2f): %s", st.cfg.name, pos["ticket"], "BUY" if buy else "SELL",
                 comment.replace("bot ", "", 1), pos.get("profit", 0.0), "ok" if ok else f"FAILED {res and res.get('comment')}")
        return ok

    async def _open(self, st: SymbolState, act: dict) -> None:
        spec, cfg = st.spec, st.cfg
        buy = act["direction"] == "BUY"
        order_type = m.ORDER_TYPE_BUY if buy else m.ORDER_TYPE_SELL
        tick = act["tick"]
        price = tick["ask"] if buy else tick["bid"]
        lot = act["lot"]

        margin_per_lot = await self.client.one("order_calc_margin", order_type, cfg.name, 1.0, price)
        account = await self.client.one("account_info")
        if account:
            lot = fit_to_margin(lot, margin_per_lot, account["margin_free"], spec)
        lot = normalize_volume(lot, spec) if lot > 0 else 0.0
        if lot <= 0:
            log.info("%s %s skipped: not enough free margin", cfg.name, act["direction"])
            return

        sign = 1 if buy else -1
        tp = round(price + sign * act["tp_dist"], spec.digits) if act["tp_dist"] > 0 else 0.0  # 0 = no take-profit
        res = await self._send(st, {
            "action": m.TRADE_ACTION_DEAL, "symbol": cfg.name, "volume": lot, "type": order_type,
            "price": price, "sl": round(price - sign * act["sl_dist"], spec.digits),
            "tp": tp, "deviation": self.cfg.deviation,
            "magic": self.cfg.magic,
            "comment": f"bot {act['direction']} {act['confidence']:.2f} R{round(act['sl_dist'] / spec.point)}",
            "type_time": m.ORDER_TIME_GTC,
        })
        if res and res.get("retcode") in m.SUCCESS_RETCODES:
            st.trades_today += 1
            st.last_entry_bar = act["bar_key"]
            log.info("%s %s %.2f lots @ %.*f conf %.2f SL %.*f TP %.*f (trades today %d)",
                     cfg.name, act["direction"], lot, spec.digits, price, act["confidence"],
                     spec.digits, price - sign * act["sl_dist"], spec.digits, tp, st.trades_today)
        else:
            log.warning("%s %s order failed: %s", cfg.name, act["direction"],
                        res and f"{res.get('retcode')} {res.get('comment')}")

    # ------------------------------------------------------------------ status

    def _maybe_status(self, account: dict, ours: List[dict]) -> None:
        if time.monotonic() - self.last_status < self.cfg.status_interval:
            return
        self.last_status = time.monotonic()
        total = sum(p.get("profit", 0.0) for p in ours)
        log.info("account balance %.2f equity %.2f free margin %.2f | open %d (P/L %.2f)",
                 account["balance"], account["equity"], account["margin_free"], len(ours), total)
        for name, st in self.states.items():
            sig = st.signal
            n_open = sum(1 for p in ours if p["symbol"] == name)
            sent = self.news.symbol_sentiment(name) if self.news else 0.0
            log.info("%-8s score %+.2f news %+.2f open %d today %d | %s", name,
                     sig.score if sig else 0.0, sent, n_open, st.trades_today, st.last_skip or "-")
