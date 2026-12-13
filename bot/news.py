"""Concurrent news scraper and per-currency sentiment.

Pulls public RSS/Atom feeds with a shared keep-alive session, all feeds in parallel, using
conditional GETs (ETag / Last-Modified) so unchanged feeds cost a 304, plus a per-feed
circuit breaker with exponential backoff so a dead or blocking source is not hammered.
Headlines are scored with a small lexicon, attributed to the currencies they mention and
decayed by age.
"""
import asyncio
import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote_plus

import aiohttp

log = logging.getLogger("news")

USER_AGENT = "tradingBot-news/1.0 (+RSS reader)"
MAX_BODY_BYTES = 2_000_000
HALF_LIFE_HOURS = 6.0

GENERAL_FEEDS = [
    "https://www.actionforex.com/feed/",
    "https://www.investing.com/rss/news_1.rss",
    "https://www.forexcrunch.com/feed/",
    "https://www.federalreserve.gov/feeds/press_all.xml",
    "https://www.ecb.europa.eu/rss/press.html",
]

CURRENCY_TERMS: Dict[str, List[str]] = {
    "USD": ["dollar", "usd", "greenback", "fed", "fomc", "powell", "treasury", "u.s."],
    "EUR": ["euro", "eur", "ecb", "lagarde", "eurozone", "euro zone"],
    "GBP": ["pound", "sterling", "gbp", "boe", "bank of england", "bailey", "cable"],
    "JPY": ["yen", "jpy", "boj", "bank of japan", "ueda"],
    "AUD": ["aussie", "aud", "rba", "reserve bank of australia", "australian dollar"],
    "CAD": ["loonie", "cad", "boc", "bank of canada", "canadian dollar"],
    "NZD": ["kiwi", "nzd", "rbnz", "new zealand dollar"],
    "CHF": ["franc", "chf", "snb", "swiss national bank"],
    "XAU": ["gold", "xau", "bullion"],
    "BTC": ["bitcoin", "btc", "crypto"],
}

BULLISH = {
    "rise", "rises", "rising", "rose", "gain", "gains", "gained", "climb", "climbs", "surge", "surges",
    "jump", "jumps", "strengthen", "strengthens", "firm", "firmer", "higher", "rally", "rallies",
    "hawkish", "hike", "hikes", "rebound", "rebounds", "advance", "advances", "boost", "bullish",
    "upbeat", "beats", "outperform", "recover", "recovers", "soar", "soars",
}
BEARISH = {
    "fall", "falls", "falling", "fell", "drop", "drops", "dropped", "slip", "slips", "slide", "slides",
    "tumble", "tumbles", "weaken", "weakens", "weaker", "lower", "dovish", "cut", "cuts", "decline",
    "declines", "plunge", "plunges", "retreat", "retreats", "losses", "pressure", "bearish", "slump",
    "sink", "sinks", "miss", "misses", "downbeat", "sell-off", "selloff",
}

_WORD = re.compile(r"[a-z][a-z\-\.']*")


@dataclass
class Headline:
    title: str
    published: float  # epoch seconds
    key: str


@dataclass
class FeedState:
    url: str
    etag: Optional[str] = None
    last_modified: Optional[str] = None
    failures: int = 0
    next_try: float = 0.0
    items: List[Headline] = field(default_factory=list)


def currencies_of(symbol: str) -> Tuple[str, str]:
    s = symbol.upper()[:6]
    return s[:3], s[3:6]


def feed_urls_for_symbols(symbols: Iterable[str]) -> List[str]:
    urls: List[str] = []
    for sym in symbols:
        base, quote = currencies_of(sym)
        q = quote_plus(f"{base} {quote} forex when:1d")
        urls.append(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en")
        urls.append(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={base}{quote}=X&region=US&lang=en-US")
    return urls


def _parse_time(text: Optional[str]) -> float:
    if not text:
        return time.time()
    text = text.strip()
    try:
        return parsedate_to_datetime(text).timestamp()
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(
            tzinfo=timezone.utc if text.endswith("Z") else None
        ).timestamp()
    except ValueError:
        return time.time()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_feed(body: bytes) -> List[Headline]:
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    out: List[Headline] = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        fields = {_local(ch.tag): (ch.text or "").strip() for ch in node}
        title = fields.get("title", "")
        if not title:
            continue
        desc = re.sub(r"<[^>]+>", " ", fields.get("description") or fields.get("summary") or "")
        text = f"{title}. {desc}"[:500]
        stamp = fields.get("pubDate") or fields.get("published") or fields.get("updated") or fields.get("date")
        key = hashlib.sha1(title.lower().encode()).hexdigest()[:16]
        out.append(Headline(text, _parse_time(stamp), key))
    return out


def score_text(text: str) -> float:
    words = _WORD.findall(text.lower())
    bull = sum(1 for w in words if w in BULLISH)
    bear = sum(1 for w in words if w in BEARISH)
    if bull + bear == 0:
        return 0.0
    return (bull - bear) / (bull + bear)


def mentioned(text_lower: str, currency: str) -> bool:
    for term in CURRENCY_TERMS.get(currency, [currency.lower()]):
        if len(term) <= 4 and term.isalpha():
            if re.search(rf"\b{re.escape(term)}\b", text_lower):
                return True
        elif term in text_lower:
            return True
    return False


def pair_mentioned(text_lower: str, base: str, quote: str) -> bool:
    return bool(re.search(rf"\b{base.lower()}\s*/?\s*{quote.lower()}\b", text_lower))


class NewsService:
    def __init__(self, symbols: Iterable[str], extra_feeds: Optional[List[str]] = None,
                 max_age_hours: float = 24.0, concurrency: int = 8):
        self.symbols = [s for s in symbols]
        urls = list(extra_feeds) if extra_feeds else GENERAL_FEEDS + feed_urls_for_symbols(self.symbols)
        self.feeds: Dict[str, FeedState] = {u: FeedState(u) for u in dict.fromkeys(urls)}
        self.max_age = max_age_hours * 3600
        self._sem = asyncio.Semaphore(concurrency)
        self._session: Optional[aiohttp.ClientSession] = None
        self.sentiment: Dict[str, float] = {}
        self.last_refresh = 0.0

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.5"},
                timeout=aiohttp.ClientTimeout(total=15),
                connector=aiohttp.TCPConnector(limit=16, ttl_dns_cache=300),
                auto_decompress=True,
            )
        return self._session

    async def close(self) -> None:
        if self._session:
            await self._session.close()

    async def _fetch(self, feed: FeedState) -> bool:
        now = time.time()
        if now < feed.next_try:
            return False
        headers = {}
        if feed.etag:
            headers["If-None-Match"] = feed.etag
        if feed.last_modified:
            headers["If-Modified-Since"] = feed.last_modified
        session = await self._get_session()
        async with self._sem:
            try:
                async with session.get(feed.url, headers=headers) as resp:
                    if resp.status == 304:
                        feed.failures = 0
                        return True
                    if resp.status != 200:
                        raise aiohttp.ClientResponseError(resp.request_info, resp.history, status=resp.status)
                    body = await resp.content.read(MAX_BODY_BYTES)
                    feed.etag = resp.headers.get("ETag")
                    feed.last_modified = resp.headers.get("Last-Modified")
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                feed.failures += 1
                backoff = min(3600.0, 30.0 * 2 ** min(feed.failures, 7))
                feed.next_try = time.time() + backoff
                log.debug("feed %s failed (%s); retry in %.0fs", feed.url, exc, backoff)
                return False
        feed.items = parse_feed(body)
        feed.failures = 0
        return True

    async def refresh(self) -> int:
        results = await asyncio.gather(*(self._fetch(f) for f in self.feeds.values()), return_exceptions=True)
        ok = sum(1 for r in results if r is True)
        self.sentiment = self.compute_sentiment()
        self.last_refresh = time.time()
        live = sum(1 for f in self.feeds.values() if f.items)
        log.info("news refresh: %d/%d feeds ok, %d with items, sentiment %s",
                 ok, len(self.feeds), live,
                 {k: round(v, 2) for k, v in self.sentiment.items() if abs(v) > 0.01})
        return ok

    def compute_sentiment(self, now: Optional[float] = None) -> Dict[str, float]:
        now = now or time.time()
        seen: Set[str] = set()
        totals: Dict[str, float] = {}
        weights: Dict[str, float] = {}
        for feed in self.feeds.values():
            for h in feed.items:
                age = now - h.published
                if h.key in seen or age > self.max_age or age < -3600:
                    continue
                seen.add(h.key)
                weight = 0.5 ** (max(age, 0) / 3600 / HALF_LIFE_HOURS)
                score = score_text(h.title)
                if score == 0.0:
                    continue
                low = h.title.lower()
                for base, quote in (currencies_of(s) for s in self.symbols):
                    if pair_mentioned(low, base, quote):
                        # "EUR/USD rises" lifts the base and lowers the quote.
                        self._add(totals, weights, base, score, weight)
                        self._add(totals, weights, quote, -score, weight)
                for cur in {c for s in self.symbols for c in currencies_of(s)}:
                    if mentioned(low, cur) and not any(pair_mentioned(low, *currencies_of(s)) for s in self.symbols):
                        self._add(totals, weights, cur, score, weight)
        # Shrink towards zero when evidence is thin: 3 units of prior weight.
        return {c: max(-1.0, min(1.0, totals[c] / (weights[c] + 3.0))) for c in totals}

    @staticmethod
    def _add(totals, weights, cur, score, weight):
        totals[cur] = totals.get(cur, 0.0) + score * weight
        weights[cur] = weights.get(cur, 0.0) + weight

    def symbol_sentiment(self, symbol: str) -> float:
        base, quote = currencies_of(symbol)
        return max(-1.0, min(1.0, self.sentiment.get(base, 0.0) - self.sentiment.get(quote, 0.0)))
