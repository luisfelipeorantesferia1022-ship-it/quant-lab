# Pre-registration: US stocks, free daily data

**Registered 2026-10-02, before any US stock price was downloaded for this
program.** The machine-readable version is `config/preregistration.json`, and
the trial ledger (`research_log/trials.jsonl`) refuses to score a variant whose
parameters differ from it.

One disclosure: `bridge_daily.py` ran on a 17-name watchlist with 2 years of
data on 2026-08-10, which is a look at the H1 idea. It used today's
constituents, no costs and no benchmark, so it is not reused, but the idea is
not virgin and the reader should know that.

## The question

Does any of four ideas earn money on US stocks **after removing what the market
did and after paying to trade**, with enough evidence to survive the number of
ideas tried? If yes, it goes to the holdout and then to paper trading. If no,
the program closes and no bot is built. Both outcomes are acceptable.

## Data and dates

| | |
|---|---|
| Source | Yahoo daily OHLCV via yfinance, split and dividend adjusted |
| Universe | S&P 500 members **as of each date**, rebuilt from Wikipedia's change log; 25 liquid ETFs for H3 |
| Research window | events starting 2006-01-01 to 2024-12-31 |
| **Holdout (locked)** | events starting 2025-01-01 to 2026-09-30. Unreadable in research phase. |
| Execution | signal at the close of day d, position opened at the close of day d+1 (one-day lag, so no signal uses the price it trades at) |

## Scoring, identical for every hypothesis

Per event: `net = position x (stock return - basket return) - |position| x round-trip cost`

* **Basket** is the equal-weight return of the same universe over the same
  window. H2 pairs are already market-neutral and use a basket of 0 with no
  hedge leg charged.
* **Cost** is per ticker and per day: 2 x (Corwin-Schultz half-spread + 0.5 bp
  regulatory + 2 bp slippage), plus 2 x 1 bp for the hedge leg. Commission 0.
  Pairs pay the stock cost on both legs, scaled by gross notional.
* Gross, zero-cost and always-long figures are reported beside the net, never
  instead of it.

**Gate (all must hold):** net mean > 0; clustered t (calendar week) >= 2.0;
DSR >= 0.95 at the effective sample size, against a hurdle built from every
trial in the ledger; ESS >= 30; >= 100 traded events; no ticker or pair above
25% of absolute net P&L; variant pre-registered.

## Hypotheses and trial budget (11 research trials)

**H1 Oversold bounce** (the screener). Liquid point-in-time members (price >= $5,
20-day dollar volume >= $20M). When SPY is above its 20-day average, a first
close with RSI(14) below 35 is a long; when below, a first close above 65 is a
short. Triple barrier at 1 x 5-day EWMA vol, 14-day expiry.
H1.a rule alone. H1.b rule + meta-model (Kelly-sized). H1.c rule alone,
restricted to the top quintile of 20-day realized vol (the screener's ranking).

**H2 Pairs.** Every January and July, take the 200 most liquid members, test
every same-sector pair over the past 252 days with Johansen (95%), keep pairs
whose OU half-life is 3 to 30 days, top 20 by trace statistic. Trade the next
six months: Kalman hedge ratio, enter when the spread is 2 stationary sd from
its mean, take profit at the mean, stop at twice the entry distance, expire at
3 half-lives (max 60 days). H2.a rule. H2.b rule + meta-model. H2.c entry at 2.5 sd.
Sector is today's GICS sector, a mild lookahead stated here.

**H3 ETF direction, full ML engine.** 25 liquid ETFs, CUSUM events at 1 x vol,
symmetric barriers, 14-day expiry, features FFD(0.35), vol, 5/20/60-day momentum,
distance from the 20-day mean, momentum relative to the ETF basket.
WeightedAlphaEngine under CPCV. H3.a as stated. H3.b CUSUM 0.5 x vol. H3.c 28-day expiry.

**H4 Weekly reversal.** On the last session of each week, rank liquid members
by 5-session return; long the bottom 10%, short the top 10%, hold 5 sessions.
H4.a all names. H4.b only names in the cheapest third by estimated spread.

## What happens next, decided now

1. Each hypothesis runs all its variants in research. Every run is a ledger trial.
2. A hypothesis with **no passing variant closes** without touching the holdout.
3. A hypothesis with a pass sends **one** variant, the one with the highest
   DSR, to the holdout. It passes if net mean > 0 and PSR >= 0.90. One look only.
4. A holdout pass goes to **8 to 12 weeks of paper trading**, with signals
   logged before outcomes are known. It must stay net positive and inside the
   research distribution before any real money.
5. Any new idea or changed parameter after today is an **amendment**: listed
   below with date and reason, given a new id, counted as a trial.

## Known limits

* Free data has no prices for many delisted names. Point-in-time membership
  fixes who is in the universe, but members without prices are lost; the share
  lost is printed with every run. If it is large, the fix is paid data (for
  example Norgate or Sharadar), which is a reason to spend money, not to ignore it.
* Corwin-Schultz is an estimate and biased low; market impact is not modelled.
* Wikipedia's change log can miss changes, and renames can look like turnover.

## Amendments

None yet.
