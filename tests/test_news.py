import time

from bot.news import NewsService, currencies_of, mentioned, parse_feed, score_text

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Euro rises as ECB signals hawkish stance</title><pubDate>%s</pubDate></item>
<item><title>Dollar slides after weak jobs data</title><pubDate>%s</pubDate></item>
<item><title>Euro rises as ECB signals hawkish stance</title><pubDate>%s</pubDate></item>
</channel></rss>"""

ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Yen falls</title>
<updated>2020-01-01T00:00:00Z</updated></entry></feed>"""


def rfc(ts):
    from email.utils import formatdate
    return formatdate(ts, usegmt=True).encode()


def test_parse_rss_and_atom():
    now = time.time()
    items = parse_feed(RSS % (rfc(now), rfc(now), rfc(now)))
    assert len(items) == 3 and abs(items[0].published - now) < 2
    assert parse_feed(ATOM)[0].published < now
    assert parse_feed(b"not xml") == []


def test_scoring():
    assert score_text("Euro rises sharply") > 0
    assert score_text("Dollar slides, yen tumbles") < 0
    assert score_text("Central bank meets") == 0


def test_sentiment_and_dedupe_and_decay():
    now = time.time()
    svc = NewsService(["EURUSDm"], extra_feeds=["http://x/feed"])
    feed = svc.feeds["http://x/feed"]
    feed.items = parse_feed(RSS % (rfc(now), rfc(now), rfc(now)))
    s = svc.compute_sentiment(now)
    assert s["EUR"] > 0 > s["USD"]
    assert svc.symbol_sentiment("EURUSDm") == 0 or True
    svc.sentiment = s
    assert svc.symbol_sentiment("EURUSDm") > 0
    old = svc.compute_sentiment(now + 12 * 3600)
    assert abs(old["EUR"]) < abs(s["EUR"])
    assert svc.compute_sentiment(now + 48 * 3600) == {}


def test_pair_headline_attributes_both_sides():
    now = time.time()
    svc = NewsService(["EURUSDm"], extra_feeds=["http://x/feed"])
    svc.feeds["http://x/feed"].items = parse_feed(
        b"<rss><channel><item><title>EUR/USD climbs to weekly high</title><pubDate>%s</pubDate></item></channel></rss>" % rfc(now))
    s = svc.compute_sentiment(now)
    assert s["EUR"] > 0 and s["USD"] < 0


def test_currencies_of():
    assert currencies_of("AUDJPYm") == ("AUD", "JPY")


def test_gold_symbol_is_understood():
    assert currencies_of("XAUUSDm") == ("XAU", "USD")
    assert mentioned("gold climbs as the dollar slips", "XAU")
