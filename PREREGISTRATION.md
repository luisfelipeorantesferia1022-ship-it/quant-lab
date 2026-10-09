# Pre-registration: US stocks, free daily data

**Status: CLOSED 2026-10-05.** All 11 variants failed the gate (ledger rows 1 to 24,
including two runs under the old cost model and an independent re-run on
Windows). No hypothesis reached the holdout, which remains unseen. Continued
in `PREREGISTRATION_BATCH2.md`. H1, H2 and H4 were re-run on survivorship-free
data under its amendment B3.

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
| Universe | S&P 500 members **as of each date**, from the dated constituent lists at github.com/fja05680/sp500 (see amendment A1); 25 liquid ETFs for H3 |
| Research window | events starting 2006-01-01 to 2024-12-31 |
| **Holdout (locked)** | events starting 2025-01-01 to 2026-09-30. Unreadable in research phase. |
| Execution | signal at the close of day d, position opened at the close of day d+1 (one-day lag, so no signal uses the price it trades at) |

## Scoring, identical for every hypothesis

Per event: `net = position x (stock return - basket return) - |position| x round-trip cost`

* **Basket** is the equal-weight return of the same universe over the same
  window. H2 pairs are already market-neutral and use a basket of 0 with no
  hedge leg charged.
* **Cost** (as amended by A4): 2 x (half-spread + 0.5 bp regulatory + 2 bp
  slippage), plus 2 x 1 bp for the hedge leg, commission 0. Half-spread is
  5 bp for stocks and 2 bp for ETFs, so a hedged stock round trip costs 17 bp
  and an ETF round trip 11 bp. (Originally a per-ticker Corwin-Schultz
  estimate; see A4 for why that was replaced.)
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
* The membership source uses point-in-time symbols, so a rename (FB to META) shows as one
  name leaving and another joining. Yahoo serves history only under the new symbol, so the
  old symbol's years are a coverage hole, counted like a delisting.

## Amendments

**A1, 2026-10-05: membership source.** Wikipedia's live article no longer carries
its change-log table, so membership cannot be rebuilt from it. Membership now
comes from github.com/fja05680/sp500 ("S&P 500 Historical Components & Changes
(Updated).csv", dated lists from 1996, built on Andreas Clenow's Norgate-based
list to 2019 and tracked index changes since). Wikipedia is still used for
current GICS sectors. Made before any stock price was downloaded; no hypothesis,
parameter or threshold changed, so it is not a trial.

**A2, 2026-10-05: H2 operational detail.** Written while building the H2 script
on synthetic data, before any stock price was on disk. Two things the
registration left open are fixed here, and every H2 variant uses them:

* *Sector for names that left the index.* Wikipedia only labels current
  members. Dropping unlabeled names would make the pair universe survivors-only,
  so each is assigned the sector whose equal-weight index its formation-window
  returns correlate with most (formation data only).
* *The Kalman spread.* A filter on log-price levels with an intercept absorbs
  every deviation into its level within days (on synthetic data it produced 3
  trades in 19 years). The hedge ratio is therefore filtered on daily log
  returns (registered delta, observation noise = formation residual variance,
  started at the formation OLS beta). The spread is the cumulative return of
  the hedged position; its mean and stationary sd are the trailing 251-session
  mean and sd, through the previous day. Entry, exits and holding cap are as
  registered.

Check of the machinery: on a synthetic panel with five planted cointegrated
pairs, trades in the planted pairs averaged +1.8% with an 87% hit rate, while
the remaining (spurious) pairs averaged -0.2%.

**A3, 2026-10-05: free data is an upper-bound screen.** The fetch returned
prices for 686 of 979 stocks that were members at some point since 2005. The
missing 293 are names that were acquired, went bankrupt or changed ticker, and
they are 20% of all member-days in the research window: 34% in 2006, falling
to 3% in 2024. That is the survivorship bias the known-limits section warned
about, and it is large. Its direction mostly flatters H1, H2 and H4 (oversold
names that kept falling to zero, and pairs that broke apart, are the ones
missing). H3 trades ETFs and is not affected.

Rule, fixed before any test has run on real data:
* A variant that FAILS on this free data is closed. It failed with the bias
  helping it.
* A variant that PASSES is not believed yet. Before the holdout it is re-run
  once on survivorship-free data (a paid source that keeps delisted names),
  and that run, logged as its own trial, is the one the gate uses.
* H3 results stand as they are.

**A4, 2026-10-05: cost model replaced, after two trials.** The first real run
charged an average round trip of 0.57% on S&P 500 stocks. Checking the
Corwin-Schultz estimator on the most liquid names showed why: on daily bars it
reads AAPL, MSFT and JPM at about 17 to 21 bp half-spread and SPY at about 9 bp,
against real quoted half-spreads well under 1 bp. It mistakes intraday
volatility for spread, so it overstated costs 10 to 30 times and biased every
test toward failing. The registration also called it "biased low", which was
wrong.

Replacement, deliberately conservative: a fixed half-spread of 5 bp for any
S&P 500 stock and 2 bp for any of the 25 ETFs, on top of the unchanged 2 bp
slippage, 0.5 bp regulatory and 1 bp hedge leg. Corwin-Schultz is kept only as
a relative liquidity rank (an H1.b feature, and the H4.b filter).

Disclosure: this was decided after seeing H1.a and H1.b under the old costs.
What was seen: H1.a zero-cost hedged mean +0.11% per event (t +2.37), net
-0.46%; H1.b zero-cost +0.003% (t +0.75). Under the new costs H1.a would still
need its +0.11% to clear 0.17% of cost, so the change does not rescue it. Both
old trials stay in the ledger and count toward the DSR hurdle; every variant,
H1.a and H1.b included, is run again under A4 and those runs are the verdicts.
