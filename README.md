# tradingBot

One process (`main.py`) trades every configured symbol, running in Docker next to the MetaTrader 5 container.

```
┌────────────── mt5 container ───────────────┐        ┌──── tradingbot container ────┐
│ MetaTrader 5 (Wine) ◄── MetaTrader5 pkg    │  HTTP  │ main.py                      │
│                         bridge_server.py ◄─┼────────┼─► engine (all symbols)       │
└────────────────────────────────────────────┘ :8001  │   news scraper (RSS, async)  │
                                                      └──────────────────────────────┘
```

The `MetaTrader5` Python package only works on Windows, so `mt5/bridge_server.py` runs under Windows
Python inside the Wine container and exposes it over HTTP (port 8001, **not** published to the host).

## Run

```bash
cp .env.example .env      # fill in MT5_* and VNC_* (already present if you use the existing .env)
docker compose up -d --build
docker compose logs -f bot
```

Start with `DRY_RUN=true` in `.env` to log orders without sending them.

## What changed versus the four scripts

- `eurusd.py`, `gbpusdm.py`, `audjpym.py`, `eurcadm.py` were identical apart from the symbol; they are replaced by
  `SYMBOLS=` (and optional per-symbol overrides, `SYMBOL_OVERRIDES`).
- **Data path**: one batched request per poll (account, positions, tick and bars for all symbols) over a
  keep-alive connection; bars are fetched once and then only the last 3 bars are requested; indicators are
  recomputed only when the latest bar changes (~1.5 ms per symbol). Polling is 1 s instead of 30 s.
- **News**: the old NewsAPI call needed a key that was never set, and queried gold for forex pairs. It is replaced by an
  async scraper over public RSS feeds (Google News, Yahoo Finance, ActionForex, Investing.com, ForexCrunch, Fed, ECB)
  fetched concurrently with ETag/Last-Modified conditional requests, per-feed backoff, de-duplication, and
  age-decayed per-currency sentiment. Sources that block bots (FXStreet, ForexLive, DailyFX) are not used.
- **Strategy**: the original needed an MA cross on exactly the last bar plus 6/8 conditions, so it rarely fired. It is now a
  weighted score (trend, MACD, RSI, stochastic, ADX with correct Wilder smoothing, candles); a fresh cross is a bonus
  rather than a requirement. Entries are limited by `ENTRY_COOLDOWN`, one entry per bar/direction, spread filter,
  stale-tick filter, daily and open-trade caps. An opposite signal closes and reverses (`REVERSE_ON_OPPOSITE`).
- **Fixes**: lot size now uses tick size/value correctly; filling mode follows what the symbol supports; the bot no
  longer exits permanently when balance dips (it pauses); netting accounts never stack positions; trailing stops
  reuse cached ATR instead of refetching bars per position; the daily counter is rebuilt from deal history on restart.

## Strategies

`STRATEGY=score` (default) is the frequent M5 scalper: a weighted indicator score (trend, MACD, RSI, stochastic, ADX,
candles) on `EURUSDm,GBPUSDm,AUDJPYm,EURCADm,XAUUSDm,BTCUSDm`, about 7-12 trades a day per FX pair and ~17 on bitcoin
(which also trades at weekends). Entry: |score| >= `CONFIDENCE_THRESHOLD`, stop 1.5×ATR, reversal on an opposite signal.

Exits protect open profit when the market turns before the target (R = the trade's initial stop distance, which the
bot writes into the order comment as `R<points>`):

- **Profit lock:** once a trade has been `PROFIT_LOCK_AT_R` (0.75) R in profit, the stop follows
  `PROFIT_LOCK_GIVEBACK_R` (0.5) R behind the best price it reached, and only ever moves forward. If price is already
  back at that level before the stop could be moved, the position is closed at market (`bot profit lock`).
- **Reversal exit:** once a trade has been `REVERSAL_EXIT_MIN_R` (0.5) R in profit, it is closed as soon as a *closed*
  bar's score no longer supports it (direction × score <= `REVERSAL_EXIT_SCORE`, 0.2), comment `bot reversal exit`.
- The take-profit is a far backstop at `TP_RR` (3.0) R, and the 2×ATR trailing stop is unchanged.

Gold and bitcoin start from 0.01 lot and stack at most 2 positions (one minimum lot already risks 2-5% of a $100
balance); gold only trades when its stop fits `MAX_RISK_AT_MIN_LOT`.

**What the exits do and do not do** (`tools/research/exit_study.py`, `live_whatif.py`): 18 exit variants were compared
on 17 months of M5. None changes the sign of the result: all lose $0.21-0.26 per trade, about the spread. The chosen
exits were slightly better than the old ones (TP 1.5R + trailing) in every test: design -$0.227 vs -$0.236, validation
-$0.237 vs -$0.256, held-out -$0.142 vs -$0.169 per trade, win rate 32% -> 48%. Replayed on 413 real trades
(9-11 Dec 2026, M1 prices): win rate 37% -> 49%, trades that went from at least +0.5R to a loss 79 -> 29, total +$18
better (paired t = 1.3, not significant). Locking earlier (break-even or a lock at +0.5R) removed every
profit-then-loss trade but made the same trades $15-17 worse, so it is not the default. Bitcoin, 52 days: +$0.05 per
trade with the old exits, +$0.08 with the new, neither significant. **The strategy still has a negative expectancy on
FX**; the exits make it lose less and give back less, they do not make it profitable.

`STRATEGY=scalp` is the selective **M5 gold scalper** (`bot/scalp.py`, `SYMBOLS=XAUUSDm`). On a closed bar more than 2
standard deviations from its 20-bar mean, with RSI(2) below 10 / above 90 and ADX below 30, between 07:00 and 17:00 UTC,
it fades the move. It exits when a bar closes back at the mean, after 15 bars, or at the stop; there is no take-profit.
It enters only within 45 s of a new bar and only when the spread is at most 10% of the stop. One position at a time.

Sizing is built for a small account. A 0.01 lot of gold loses $1 per $1 move, so the tested 2.5×ATR stop (about $12) is
12% of a $100 balance. The bot instead uses `stop = min(2.5×ATR, MAX_RISK_AT_MIN_LOT × balance)` (5% by default), and
skips the trade when that would be tighter than `SCALP_MIN_STOP_ATR` (1.0) ATRs. The log then says
`too volatile for balance`. As the balance grows the stop relaxes to the full 2.5×ATR (from about $250); as it shrinks,
fewer signals qualify, so the bot trades less.

**What to expect (0.01 lot, spread charged, `tools/research/gold_scalp_sizing.py`):** design +$0.22/trade, validation
+$0.56, held-out +$0.26 (238 trades, t = 0.5): positive in all three periods and statistically indistinguishable from
zero in each. Losses are bounded near 5% of the balance, but the worst drawdown at a fixed 0.01 lot was $87-102, i.e. about
the whole account. Simulated with the bot's balance-following cap, fresh $100 accounts over ~3 months (34 start dates)
ended at a median of $81; 38% finished above $100, 38% below $70, worst $31, best $753. Treat it as a forward test on a
demo account, not as income. The bot logs a warning if it is started on a real account.

`STRATEGY=trend` is an H4 Donchian breakout (`bot/trend.py`, set `SYMBOLS=EURUSDm,GBPUSDm,AUDJPYm,EURCADm,XAUUSDm`):
enter when a *closed* bar breaks the prior 30-bar high/low in the direction of the EMA(200); hard stop 2×ATR, no
take-profit, exit when a closed bar breaks the 10-bar channel on the other side; one position per symbol. News is not
used. Sizing is 1% risk per trade, but a trade is skipped when even the minimum lot (0.01) would lose more than
`MAX_RISK_AT_MIN_LOT` (default 5%) of the balance. The log line says `stop too wide for balance: min lot risks N%`.
It has the only edge that held up on more than one period, but it is thin and takes few trades on $100.

### What the research found (`tools/research`, ~8 years of Exness H1/H4 and 2.4 years of M15)

- **Score strategy (old):** negative expectancy after spreads at every threshold on M15 (-0.13R/trade, t = -12) and H1
  (-0.06R, t = -5); about break-even on H4. Spread cost is why: pairs rank almost exactly by spread / ATR.
- **Tried and rejected** (negative or zero out-of-sample): RSI(3) pullback in trend, Bollinger mean reversion, London
  breakout (M15). All are negative on H1; none is better than break-even on H4.
- **H4 Donchian breakout:** the only family positive in both the first 60% (train) and last 40% (test) of the data:
  +0.04R / +0.06R per trade, 7-8 of 10 symbols positive on test. Parameters were chosen on train only. Against 60
  random-entry runs with the same exits it ranks at the 90th-93rd percentile (p about 0.07-0.10): suggestive,
  **not statistically conclusive**. Per symbol the edge is mostly XAUUSD (+0.18R over 13 years) and GBPJPY (+0.13R);
  EURUSD, GBPUSD, EURCAD, USDJPY are indistinguishable from zero.
- **Scalping (M1/M5): no edge found** (`scalp_*.py`, 80k bars per series: ~1 year of M5, ~78 days of M1; five families,
  ~120 configurations; tuned on the first 50%, checked on the next 25%, judged once on a last 25% never looked at):
  - FX (9 pairs): **0 of 76 configurations were positive on both train and validation**; typical loss -0.1 to -0.25R per
    trade. Spread is 0.2-0.4× the average M5 bar range (0.5-1.0× on M1), so costs eat the move. Gating entries to cheap
    moments made it worse (-0.35R): cheap moments are also the quiet ones.
  - Gold (spread only ~0.04× of an M5 bar): every family averages -0.02R to -0.09R, except mean reversion (+0.04R on train,
    -0.06R on validation on average). Gold M1: mostly negative; the few positives have 25-50 trades.
  - The one candidate chosen in advance (gold M5 reversion, the `scalp` strategy) scored +0.050R train, +0.009R validation and
    **+0.020R on the held-out period (n=323, t=0.4)**, beating 72% of random-entry runs: indistinguishable from zero.
  - $100 account: its median stop is $13, so at the 5% cap it takes 0 of 323 trades; at a 10% cap the result swings
    from +172% to -62% depending on the start month (luck, not edge).
  - Why: with no predictive edge, expectancy ≈ -(spread / stop). On these instruments that is already -0.08R (gold) to
    -0.25R (FX) before any mistake, and a scalper pays it on every trade, hundreds of times a year.
- **Quantitative study, December 2026** (36 instruments; 100k bars each of M1 / M5 / M15 = 97 days / 1.4 years / 4 years;
  design 60% / validation 20% / held-out 20%). The question asked was "where is a predictable move bigger than its cost?"
  - **Cost.** Recorded spread as a share of an average M5 bar: USTEC 3%, US30 4%, BTCUSD 4%, XAUUSD 5%, US500 7%, USOIL 11%,
    then FX from 18% (USDJPY) and 27% (EURUSD, GBPUSD) to 45% (EURCAD) and 100% (EURGBP). FX is the most expensive class to
    scalp on this account by a factor of 4 to 30.
  - **Predictability.** Every series is within a few percent of a random walk (lag-1 autocorrelation below 0.03 everywhere).
    The statistically real mean reversion is in the expensive pairs (EURCAD variance ratio 0.93 at 30 minutes, z = -5.5;
    GBPUSD, EURUSD); gold and the indices are almost perfectly unpredictable from past prices.
  - **Edge vs cost.** Fading a stretched FX move captures 0.05 to 0.5 spreads before cost, so about -1 spread per trade net.
    A ridge-regression forecast (own returns over 1-36 bars, shock terms, range position, related instruments) does predict
    FX out of sample (correlation up to +0.037, z = 5), but its forecast move is 3-5% of the spread on a typical bar and only
    23-47% of the spread in its most confident 1% of bars. It cannot pay for a trade.
  - **Candidates that reached a held-out test.** US30 M5 next-bar forecast: +4.3 spreads/trade on validation (t = 2.8), then
    **-4.0 spreads/trade held out (888 trades, t = -2.2)**; rejected. USDJPY drift into the 03:00 UTC Singapore fixing:
    +0.7 pips net in 2022-2025 (t = 1.7), **-0.07 pips held out**; the gross effect (about 1 pip) now equals the spread.
    Index "shock continuation" disappeared once overlapping events were de-clustered.
  - **Traps found.** Bar spreads are the per-bar minimum. Bars are bid prices, so the spread widening at the 21:00-23:00 UTC
    rollover shows up as a fake, highly "significant" dip-and-recovery (GBPUSD t > 10) that a backtest charging minimum
    spreads reports as a profitable night scalper. Live spreads on this demo server are constant and equal to the recorded
    value in liquid hours; a real account's spreads float and widen at news.
  - **Conclusion.** No scalping rule tested has a significantly positive held-out expectancy. The least bad is the gold M5
    mean-reversion scalper, which is why `STRATEGY=scalp` trades XAUUSD only, in liquid hours, with a stop sized to the balance.
- **A $100 account is the binding constraint.** The minimum lot is 0.01, so risk per trade is set by the stop, not by
  `RISK_PER_TRADE`. An H4 stop on EURUSD is ~50 pips = ~$5 (5% of $100); on XAUUSD it is ~$37 (a 0.01 lot loses $1 per
  $1 move). XAUUSD is therefore **in `SYMBOLS` but will not trade until the balance is roughly $750+** (5% cap) and the
  four FX pairs only trade when their stop is under ~50 pips. Fresh $100 accounts started in every month of history
  and run for 12 months (`account_sim.py`):

  | per-trade cap | median final | 10th pct | 90th pct | ended < $50 | median max drawdown |
  |---|---|---|---|---|---|
  | 4% | $100 | $86 | $128 | 0% | 18% |
  | **5% (default)** | $100 | $81 | $176 | 0% | 31% |
  | 7% | $96 | $46 | $265 | 15% | 43% |
  | 10% | $92 | $29 | $255 | 32% | 58% |

  Median outcome is flat, not profitable. Raising the cap widens the tails in both directions. Do not read the
  upside of a single backtest path (several hundred percent) as an expectation: it comes from a few lucky runs.
- **Not modelled:** swaps / overnight financing (matters for multi-day H4 holds, especially XAUUSD), requotes and
  slippage on stops. Broker spreads were not recorded for old bars, so they are replaced by the recent median; the
  recorded value is the minimum spread inside each bar.

## Configuration

See `.env.example`. Useful knobs: `STRATEGY` (`score` | `scalp` | `trend`), `SYMBOLS`, `PROFIT_LOCK_AT_R`, `REVERSAL_EXIT_MIN_R`, `TP_RR`, `MAX_RISK_AT_MIN_LOT`, `SCALP_MIN_STOP_ATR`,
`SCALP_START_HOUR` / `SCALP_END_HOUR`, `RISK_PER_TRADE`, `TREND_ENTRY_BARS`,
`TREND_EXIT_BARS`, `TREND_STOP_ATR`, `ENTRY_WINDOW`, `DRY_RUN`. For `STRATEGY=score`: `TIMEFRAME`, `CONFIDENCE_THRESHOLD`,
`ENTRY_COOLDOWN`, `MAX_RISK_PER_TRADE`, `MIN_SL_POINTS`, `TP_RR`, `NEWS_ENABLED`.
The trend strategy ignores `SL_ATR_MULT`, `TP_RR` and `TRAIL_ATR_MULT` on purpose, because it was only validated with its own exits.

## Tests and backtest

```bash
docker run --rm -v "$PWD":/app -w /app python:3.12-slim sh -c \
  'pip install -q -r requirements.txt -r requirements-dev.txt && pytest'
```

`tools/backtest.py` replays the score strategy on bars dumped from the bridge (usage in its docstring). On ~100 days of
M5 data for all 28 majors and crosses the score strategy had a negative expectancy after spread on every pair at every
threshold. The broader comparison of strategies is in `tools/research` (see above). Keep the bot on a demo account until
you have your own evidence.

## MT5 terminal login

The bot refuses to trade until the terminal reports it is connected to the broker (`terminal_info().connected`).
If the logs say "MT5 terminal is not connected", open the VNC UI (http://127.0.0.1:3031) and log in once via
*File → Login to Trade Account*; this was not verified here: see the note in the hand-off summary.

`mt5/wine_ipc_patch.py` works around `MetaTrader5.initialize()` timing out with `-10005 IPC timeout` under Wine, so the
bridge can start before the terminal is connected.
