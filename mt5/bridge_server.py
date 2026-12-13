"""HTTP/JSON bridge exposing the MetaTrader5 package to other containers.

Runs under Windows Python inside Wine (next to terminal64.exe), so it must stay
Python 3.9 compatible and use only the standard library plus MetaTrader5/numpy.

POST /rpc    {"calls": [{"fn": "symbol_info_tick", "args": ["EURUSDm"]}, ...]}
             -> {"connected": bool, "results": [{"ok": true, "data": ...}, ...]}
             All calls in one request run back-to-back under one lock, which keeps
             the (not thread-safe) MT5 API serialized and costs a single round trip.
GET  /health -> {"initialized": bool, "connected": bool, ...}

Datetimes are sent as {"__dt__": <unix seconds>}. Bar arrays are returned columnar:
{"__rates__": true, "columns": {"time": [...], "open": [...], ...}}.
"""
import datetime as dt
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wine_ipc_patch  # noqa: F401,E402  (must precede the MetaTrader5 import)
import MetaTrader5 as mt5  # noqa: E402
import numpy as np  # noqa: E402

PORT = int(os.environ.get("BRIDGE_PORT", "8001"))
TOKEN = os.environ.get("BRIDGE_TOKEN", "")
TERMINAL_PATH = os.environ.get("MT5_TERMINAL_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
REINIT_COOLDOWN = 3.0

ALLOWED = {
    "terminal_info", "account_info", "symbol_info", "symbol_info_tick", "symbol_select",
    "copy_rates_from_pos", "positions_get", "orders_get", "order_send", "order_check",
    "order_calc_margin", "history_deals_get", "last_error", "version",
}

_lock = threading.Lock()
_initialized = False
_last_init_attempt = 0.0


def log(msg):
    sys.stderr.write("[bridge] %s\n" % msg)
    sys.stderr.flush()


def _init_kwargs():
    kwargs = {"path": TERMINAL_PATH, "timeout": 15000}
    login = os.environ.get("MT5_LOGIN")
    if login and os.environ.get("MT5_PASSWORD") and os.environ.get("MT5_SERVER"):
        kwargs.update(login=int(login), password=os.environ["MT5_PASSWORD"], server=os.environ["MT5_SERVER"])
    return kwargs


def ensure_initialized():
    global _initialized, _last_init_attempt
    if _initialized and mt5.terminal_info() is not None:
        return True
    _initialized = False
    now = time.time()
    if now - _last_init_attempt < REINIT_COOLDOWN:
        return False
    _last_init_attempt = now
    if mt5.initialize(**_init_kwargs()):
        _initialized = True
        log("initialized terminal build %s" % (mt5.version(),))
        return True
    log("initialize failed: %s" % (mt5.last_error(),))
    return False


def to_jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            return {"__rates__": True, "columns": {n: value[n].tolist() for n in value.dtype.names}}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "_asdict"):
        return {k: to_jsonable(v) for k, v in value._asdict().items()}
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return str(value)


def from_jsonable(value):
    if isinstance(value, dict):
        if set(value) == {"__dt__"}:
            return dt.datetime.utcfromtimestamp(value["__dt__"])
        return {k: from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_jsonable(v) for v in value]
    return value


def run_call(call):
    fn = call.get("fn")
    if fn not in ALLOWED:
        return {"ok": False, "error": "function not allowed: %r" % (fn,)}
    try:
        args = from_jsonable(call.get("args", []))
        kwargs = from_jsonable(call.get("kwargs", {}))
        if fn in ("order_send", "order_check") and len(args) == 1 and isinstance(args[0], dict):
            # This package build rejects a positional request dict; it only accepts keyword arguments.
            args, kwargs = [], args[0]
        data = getattr(mt5, fn)(*args, **kwargs)
        return {"ok": True, "data": to_jsonable(data), "last_error": list(mt5.last_error()) if data is None else None}
    except Exception as exc:  # noqa: BLE001 - report any MT5 failure to the caller
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


def handle_rpc(calls):
    with _lock:
        if not ensure_initialized():
            return {"connected": False, "error": "terminal not initialized", "results": []}
        results = [run_call(c) for c in calls]
        info = mt5.terminal_info()
        return {"connected": bool(info and info.connected), "results": results}


def handle_health():
    with _lock:
        ready = ensure_initialized()
        info = mt5.terminal_info() if ready else None
        return {
            "initialized": ready,
            "connected": bool(info and info.connected),
            "trade_allowed": bool(info and info.trade_allowed),
            "build": info.build if info else None,
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mt5-bridge"

    def log_message(self, fmt, *args):
        pass

    def _authorized(self):
        return not TOKEN or self.headers.get("X-Bridge-Token") == TOKEN

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/health":
            return self._send(200, handle_health())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path != "/rpc":
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            calls = json.loads(self.rfile.read(length))["calls"]
        except (ValueError, KeyError, TypeError) as exc:
            return self._send(400, {"error": "bad request: %s" % exc})
        self._send(200, handle_rpc(calls))


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    log("listening on 0.0.0.0:%d (auth %s)" % (PORT, "on" if TOKEN else "off"))
    with _lock:
        ensure_initialized()
    server.serve_forever()


if __name__ == "__main__":
    main()
