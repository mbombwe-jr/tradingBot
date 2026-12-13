"""Async client for the MT5 HTTP bridge (see mt5/bridge_server.py).

One persistent keep-alive connection, and every poll is a single batched request.
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

log = logging.getLogger("mt5")

ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
TRADE_ACTION_DEAL = 1
TRADE_ACTION_SLTP = 6
ORDER_TIME_GTC = 0
ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2
POSITION_TYPE_BUY = 0
POSITION_TYPE_SELL = 1
ACCOUNT_MARGIN_MODE_RETAIL_NETTING = 0
ACCOUNT_MARGIN_MODE_EXCHANGE = 1
ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
ACCOUNT_TRADE_MODE_REAL = 2
SYMBOL_TRADE_MODE_FULL = 4
DEAL_ENTRY_IN = 0
SYMBOL_FILLING_FOK = 1
SYMBOL_FILLING_IOC = 2

RETCODE_PLACED = 10008
RETCODE_DONE = 10009
RETCODE_DONE_PARTIAL = 10010
RETCODE_INVALID_FILL = 10030
SUCCESS_RETCODES = {RETCODE_PLACED, RETCODE_DONE, RETCODE_DONE_PARTIAL}


class BridgeError(Exception):
    pass


def call(fn: str, *args: Any, **kwargs: Any) -> dict:
    out: Dict[str, Any] = {"fn": fn}
    if args:
        out["args"] = list(args)
    if kwargs:
        out["kwargs"] = kwargs
    return out


def dt(epoch: float) -> dict:
    return {"__dt__": int(epoch)}


class MT5Client:
    def __init__(self, base_url: str, token: str = "", timeout: float = 15.0):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Bridge-Token"] = token
        self._base = base_url
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        connector = aiohttp.TCPConnector(limit=4, keepalive_timeout=60)
        self._session = aiohttp.ClientSession(connector=connector, headers=headers, timeout=self._timeout)

    async def close(self) -> None:
        await self._session.close()

    async def health(self) -> dict:
        async with self._session.get(f"{self._base}/health") as resp:
            resp.raise_for_status()
            return await resp.json()

    async def batch(self, calls: List[dict]) -> Tuple[bool, List[Optional[Any]]]:
        """Run several MT5 calls in one round trip. Returns (terminal_connected, results).

        A failed call yields None in its slot (details are logged); a bridge-level failure raises.
        """
        try:
            async with self._session.post(f"{self._base}/rpc", json={"calls": calls}) as resp:
                resp.raise_for_status()
                payload = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise BridgeError(f"bridge unreachable: {exc}") from exc

        if payload.get("error"):
            raise BridgeError(payload["error"])

        results: List[Optional[Any]] = []
        for request, res in zip(calls, payload["results"]):
            if not res.get("ok"):
                log.warning("%s failed: %s", request["fn"], res.get("error"))
                results.append(None)
            else:
                results.append(res["data"])
        return bool(payload.get("connected")), results

    async def one(self, fn: str, *args: Any, **kwargs: Any) -> Optional[Any]:
        _, results = await self.batch([call(fn, *args, **kwargs)])
        return results[0]
