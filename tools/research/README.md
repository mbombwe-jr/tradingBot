# Strategy research

Scripts used to compare strategies on broker history (see the main README for the findings). Nothing here
is imported by the bot except as a reference: `bot/trend.py` is the production copy of `strat.donchian`, and
`verify_live_signals.py` checks that the two give identical signals on real data.

| file | purpose |
|---|---|
| `fetch_history.py` | download bars from the bridge into `data/<symbol>.json` (see its docstring) |
| `lib.py` | simulator (next-bar-open fills, per-bar spread, stops before targets), `portfolio()` for a shared small account with min-lot sizing |
| `strat.py` | vectorised strategies: `baseline` (the old score model), `donchian`, `pullback`, `bollinger_rev`, `london_break`, `random_entry` (control) |
| `walkforward.py` | `python walkforward.py base|donch|pull|boll|lon`: train (first 60%) vs test (last 40%) expectancy in R |
| `permutation_test.py` | compares a strategy with 60 random-entry runs that use the same exits and stops |
| `account_sim.py` | fresh $100 accounts started in every month, 12 months each |
| `verify_live_signals.py` | `bot.trend.analyze_trend` vs the research signals, bar by bar |
| `fetch_scalp_history.py`, `scalp.py` | M1/M5 data and the scalping strategy families (pullback, reversion, breakout, burst, opening-range) |
| `scalp_walkforward.py`, `scalp_variants.py` | grid on the first 50% (train) / next 25% (validation) of each series; the last 25% is never printed |
| `scalp_final.py` | one-shot held-out test of the chosen scalper + random-entry control + $100 account |
| `verify_scalp_signals.py` | `bot.scalp.analyze_scalp` vs the research signals, bar by bar |

## Quantitative study (cost vs predictability)

| file | purpose |
|---|---|
| `fetch_npz.py`, `qlib.py` | paged download into `data/<symbol>_<TF>.npz` (the terminal serves at most 100,000 bars per timeframe) and the loader |
| `cost_model.py` | `rank`: spread vs the size of an M5 bar for every instrument; `live`: recorded bar spread vs sampled live quotes |
| `market_stats.py` | `vr` variance ratios with robust z, `cond` move after a stretched move net of spread, `tod` time-of-day drift with split-half stability, `leadlag` |
| `shock_study.py` | de-clustered event study (follow a k-bar shock for h bars), design / validation windows only |
| `alpha.py`, `alpha_diag.py`, `edge_budget.py` | ridge-regression forecast of the next bars + cost-aware trading rule; diagnostics; forecastable move vs spread |
| `alpha_final.py` | one-shot held-out test of the chosen candidate (M1 re-pricing, random-timing control, $100 account) |
| `tod_study.py` | the 02:45-03:00 UTC JPY drift: profile, by-year trade, pre-sample and held-out test |
| `exit_study.py` | 18 exit variants for the score strategy (targets, break-even, profit lock, reversal exit) on design / validation / held-out data |
| `live_review.py`, `live_whatif.py`, `engine_replay.py` | review of real trades from broker deals + bot log; replay of those trades on M1 bars with other exits; the same replay through the bot's own engine code (parity check) |
| `gold_scalp_sizing.py` | the gold scalper in dollars at 0.01 lot: stop variants, the risk-capped stop the bot uses, held-out test, $100 account simulation |

Protocol: first 60% of each series = design, next 20% = validation, last 20% = held out and read once per candidate.
The bar `spread` field is the **minimum** spread inside the bar (an M5 bar's value equals the minimum of its M1 bars).

Run from this folder with numpy available, e.g. `RESEARCH_DATA=data python walkforward.py donch`
(or inside the bot image: `docker run --rm -v $PWD:/o -w /o -e RESEARCH_DATA=/o/data --entrypoint python tradingbot-bot walkforward.py donch`).

Caveats baked into the data: the broker's recorded spread is 0 for old bars, so zeros are replaced by the symbol's recent
median spread; swaps/overnight financing are not modelled; stop orders fill at their level (or the open if gapped).
