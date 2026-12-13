"""Engine <-> HTTP client against a fake bridge speaking the real /rpc protocol."""
import time

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from bot import mt5_client as m
from bot.config import load_config
from bot.engine import TradingEngine

INFO = {"point": 0.00001, "digits": 5, "trade_tick_size": 0.00001, "trade_tick_value": 1.0, "volume_min": 0.01,
        "volume_max": 100.0, "volume_step": 0.01, "trade_stops_level": 0, "filling_mode": 1, "trade_mode": 4}
ACCOUNT = {"balance": 1000.0, "equity": 1000.0, "margin_free": 900.0, "margin_level": 0.0, "margin_mode": 2,
           "login": 1, "server": "demo", "currency": "USD", "leverage": 100}


class FakeBridge:
    def __init__(self, connected=True):
        self.connected = connected
        self.orders = []
        self.rpc_requests = 0
        self.tick_n = 0

    def rates(self, count):
        n = 400
        t0 = int(time.time()) // 300 * 300 - (n - 1) * 300
        close = 1.1 + np.cumsum(np.full(n, 0.0003) + np.random.default_rng(3).normal(0, 0.00003, n))
        open_ = np.concatenate(([close[0] - 0.0003], close[:-1]))
        cols = {
            "time": [t0 + i * 300 for i in range(n)], "open": open_.tolist(),
            "high": (np.maximum(open_, close) + 0.00005).tolist(), "low": (np.minimum(open_, close) - 0.00005).tolist(),
            "close": close.tolist(), "tick_volume": [10] * n}
        return {"__rates__": True, "columns": {k: v[-count:] for k, v in cols.items()}}

    def handle(self, c):
        fn, args, kwargs = c["fn"], c.get("args", []), c.get("kwargs", {})
        if fn == "account_info":
            return ACCOUNT
        if fn in ("positions_get", "history_deals_get"):
            return []
        if fn == "symbol_select":
            return True
        if fn == "symbol_info":
            return INFO
        if fn == "symbol_info_tick":
            self.tick_n += 1
            return {"bid": 1.2000, "ask": 1.20012, "time_msc": self.tick_n}
        if fn == "copy_rates_from_pos":
            return self.rates(args[3])
        if fn == "order_calc_margin":
            return 50.0
        if fn == "order_send":
            self.orders.append(kwargs)
            return {"retcode": m.RETCODE_DONE, "comment": "ok"}
        raise AssertionError(fn)

    async def rpc(self, request):
        self.rpc_requests += 1
        calls = (await request.json())["calls"]
        return web.json_response({"connected": self.connected,
                                  "results": [{"ok": True, "data": self.handle(c)} for c in calls]})


async def run_engine(monkeypatch, bridge, polls):
    app = web.Application()
    app.router.add_post("/rpc", bridge.rpc)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setenv("SYMBOLS", "EURUSDm,GBPUSDm")
    monkeypatch.setenv("NEWS_ENABLED", "false")
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.1")
    monkeypatch.setenv("BRIDGE_URL", str(server.make_url("")))
    cfg = load_config()
    client = m.MT5Client(cfg.bridge_url)
    eng = TradingEngine(cfg, client, None)
    for st in eng.states.values():
        st.tick_changed_at = time.monotonic() - 1000
    try:
        for _ in range(polls):
            await eng.tick()
    finally:
        await client.close()
        await server.close()
    return eng


async def test_full_poll_trades_every_symbol(monkeypatch):
    bridge = FakeBridge()
    eng = await run_engine(monkeypatch, bridge, polls=4)
    assert eng.ready
    symbols = {o["symbol"] for o in bridge.orders}
    assert symbols == {"EURUSDm", "GBPUSDm"}
    assert all(o["type"] == m.ORDER_TYPE_BUY and o["sl"] < o["price"] < o["tp"] for o in bridge.orders)
    # after the first (full-history) poll the cache only asks for the last few bars
    assert eng.states["EURUSDm"].cache.request_count() == 3
    assert eng.states["EURUSDm"].cache.size == 300 or eng.states["EURUSDm"].cache.size >= 60


async def test_disconnected_terminal_never_trades(monkeypatch):
    bridge = FakeBridge(connected=False)
    eng = await run_engine(monkeypatch, bridge, polls=3)
    assert not eng.ready and bridge.orders == []
