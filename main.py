"""Single entry point: runs the trading engine for every configured symbol plus the news scraper."""
import asyncio
import logging
import signal

from bot.config import load_config
from bot.engine import TradingEngine
from bot.mt5_client import MT5Client
from bot.news import NewsService

log = logging.getLogger("main")


async def news_loop(news: NewsService, interval: float) -> None:
    while True:
        try:
            await news.refresh()
        except Exception:  # noqa: BLE001
            log.exception("news refresh failed")
        await asyncio.sleep(interval)


async def amain() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)-7s %(name)-7s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("aiohttp").setLevel(logging.WARNING)

    client = MT5Client(cfg.bridge_url, cfg.bridge_token)
    news = NewsService([s.name for s in cfg.symbols], cfg.news_feeds, cfg.news_max_age_hours) if cfg.news_enabled else None
    engine = TradingEngine(cfg, client, news)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, engine.stop)

    tasks = [asyncio.create_task(engine.run(), name="engine")]
    if news:
        tasks.append(asyncio.create_task(news_loop(news, cfg.news_refresh), name="news"))
    try:
        await tasks[0]
    finally:
        for t in tasks[1:]:
            t.cancel()
        if news:
            await news.close()
        await client.close()
        log.info("stopped; open positions keep their broker-side SL/TP")


if __name__ == "__main__":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    asyncio.run(amain())
