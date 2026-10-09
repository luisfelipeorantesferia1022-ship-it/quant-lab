# Pre-registration, batch 2: slow strategies on survivorship-free data

**Status: CLOSED 2026-10-09.** All 7 variants failed the gate (ledger rows 25 to
31). Closest: H6.a low volatility, beta-hedged, +0.37% a month per position
after costs, clustered t 2.41, portfolio Sharpe 0.55 a year against a hurdle
of 0.47, DSR 0.637 (needs 0.95). Momentum (H5) and gross profitability (H8)
were at or below zero after hedging; ETF trend (H7) lowered volatility and
drawdowns but gave up return against buy-and-hold; sector rotation (H9) was
negative. No hypothesis reaches the holdout, which remains unseen. Per the
section "What a pass means here", the program closes: no batch 3.
Amendment B3 then re-ran batch 1's stock hypotheses on this data (rows 32
to 39): all 8 failed as well.

**Registered 2026-10-06, before any Sharadar data was purchased or downloaded.**
Machine-readable specs: `config/preregistration.json` (H5 to H9). The trial
ledger refuses any variant whose parameters differ from it.

## Why this batch exists, and what was already seen

Batch 1 (`PREREGISTRATION.md`) closed with all 11 variants failing, on free
data whose survivorship bias favoured them. Its two strongest pre-cost signals
were short-horizon (+0.11% per event oversold bounce, +0.08% weekly reversal)
and smaller than the 0.17% cost of trading them. This batch moves to monthly
holding periods, where the same costs are charged roughly once a month instead
of once a week, and to effects with long published records.

Disclosure of prior exposure, so the reader can discount accordingly: the
people designing this batch know the published literature on every effect
below, including that momentum and low volatility were weak in US large caps
over parts of 2009 to 2024. No backtest of any batch 2 specification has been run on any
data before this registration.

## Data

| | |
|---|---|
| Source | Sharadar Bundle, full history (bulk CSV), bought for this batch |
| Prices | `SEP` stocks, total-return adjusted close (`closeadj`), active and delisted |
| Identity | `TICKERS` permaticker; Sharadar gives reused tickers unique symbols |
| Universe | `SP500` table: membership as of each date |
| Fundamentals | `SF1`, dimension **ART** (as-reported, trailing twelve months, never restated), used only from its filing date (`datekey`) |
| ETFs (H7, H9) | the Yahoo ETF files already on disk; cross-checked against Sharadar `SFP` in D6 |
| Research window | positions opened 2006-01-01 to 2024-12-31 |
| **Holdout (locked)** | positions opened 2025-01-01 to 2026-09-30 |

## Data acceptance check (must pass BEFORE any batch 2 test runs)

`data_check.py` computes these and writes `research_log/data_check_batch2.json`.
If any fails, no test runs. The fix is plumbing (parsing, mapping) or a
different vendor, never a change to a hypothesis.

* **D1 coverage**: at least 97% of S&P 500 member-days, 2006 to 2024, have a price.
* **D2 failures are present**: at least 90% of index members that later delisted
  have prices up to within 10 sessions of their last trading date, and Lehman
  Brothers and Washington Mutual are in the data with a final price below $1.
* **D3 agreement**: for stocks also in the Yahoo download, the median
  correlation of daily total returns over 2010 to 2024 is at least 0.99.
* **D4 hygiene**: no duplicate (ticker, date) rows, no non-positive prices, and
  fewer than 0.1% of rows with a one-day move beyond ±50%.
* **D5 membership**: between 480 and 510 members on at least 99% of days.
* **D6 ETFs**: Sharadar and Yahoo daily returns correlate at least 0.999 for
  every ETF present in both.
* **F1 fundamentals**: at least 90% of non-financial member-months have a gross
  profit and total assets figure filed before the signal date.

## Common rules for every batch 2 hypothesis

* **Monthly.** The signal is computed at the close of the last session of each
  month (day d). Positions open at the close of d+1 and are held until the
  close of the session after the next month-end. One event per (name, month).
* **Stock universe**: S&P 500 members on day d, price at least $5, 20-day average
  dollar volume at least $20M, at least 273 sessions of price history.
* **Basket**: equal-weight total return of that same universe over the same
  holding window.
* **Costs, charged on turnover only**: per side 5 bp half-spread + 2 bp slippage
  + 0.5 bp regulatory for a stock (2 bp half-spread for an ETF), plus 1 bp per
  side for the hedge leg. A name held in consecutive months pays to enter once
  and to exit once, not every month. Commission 0.
* **Delisting**: a stock that stops trading mid-hold exits at its last close.
  As a sensitivity, performance-related delistings (bankruptcy, liquidation,
  regulatory) instead return -30% from the last close (Shumway 1997). **A stock
  hypothesis must pass under both delisting policies.**
* **Gate**: unchanged from batch 1 (net mean > 0, clustered t >= 2, DSR >= 0.95
  at the effective sample size against a hurdle built from every ledger
  trial, ESS >= 30, >= 100 traded events, no name above 25% of |net P&L|).
* **Holdout and paper trading**: unchanged. One holdout look per hypothesis for
  its best passing variant; a holdout pass goes to 8 to 12 weeks of paper
  trading before any real money.

## Hypotheses (7 research trials)

**H5 Momentum.** Score: total return from 252 to 21 sessions before d (12-1).
* H5.a: long the top decile, hedged with the basket.
* H5.b: long the top decile and short the bottom decile, each leg hedged.

**H6 Low volatility, beta-hedged.** Score: standard deviation of daily log
returns over the 252 sessions to d. Beta of each name against the basket over
the same 252 sessions.
* H6.a: long the lowest-vol decile, each position hedged with beta x basket,
  so a low-beta stock is not penalised for lagging a rally.

**H8 Quality (gross profitability, Novy-Marx 2013).** Score: trailing-twelve-
month gross profit / total assets from the latest ART filing whose `datekey` is
at least one day before d. Financial Services sector excluded (gross profit is
not meaningful for banks), from both the ranking and the basket.
* H8.a: long the top decile, hedged with the basket.

**H7 ETF trend vs buy-and-hold.** The 25 ETFs. Each ETF has a risk-scaled size
0.10 / (63-session annualised vol), capped at 3. Trend says hold or step aside
each month. Scored as the DIFFERENCE from always holding the same size: when
trend says hold, the difference is 0; when it says step aside, the difference
is minus that month's return. Cost only when the signal flips. So this asks
"did stepping aside beat staying in?", not "did trend make money?".
* H7.a: hold while the 12-month total return is positive.
* H7.b: hold while the month-end close is above its 10-month average.

**H9 Sector rotation.** The sector SPDRs available on day d (XLB XLE XLF XLI XLK
XLP XLU XLV XLY, XLRE from 2015, XLC from 2018). Score: 12-1 momentum.
* H9.a: long the top 3, hedged with the equal-weight basket of available sectors.

## What a pass means here

A batch 2 pass must clear the gate in research, under both delisting policies
for stock hypotheses, then the holdout, then paper trading. Failing any of
those closes the hypothesis. If all seven fail, the program closes: no batch 3
of similar ideas, because at that point further batches would be searching,
not testing.

## Amendments

**B1, 2026-10-06: DSR measured on the portfolio, not per position.** Found
while validating the batch 2 scripts on synthetic data, before any Sharadar
data was downloaded and before any batch 2 test ran on real data. With a
strongly planted momentum effect (+0.81% a month after costs, clustered
t = 4.7) the event-level DSR read only 0.965: it judges each position's noise
as if it never diversified, while the effective sample size counts the
overlapping positions of a month as one. For portfolio strategies that makes
DSR far stricter than intended. The DSR check is therefore computed on the
portfolio's net return per holding period (positions' net P&L summed and
divided by book size; for H7, the number of live ETF sleeves), with T = the
number of months, and a hurdle SR0 = sqrt(1/T) x [(1-g)Z(1-1/N) + g Z(1-1/(Ne))]
where N counts every research trial on the ledger, batch 1 included. On the
synthetic checks: strong planted effect DSR 1.000 (PASS), a planted effect
at t = 1.8 DSR 0.915 (FAIL), no effect DSR 0.352 (FAIL). Every other gate
condition is unchanged.

What this implies, stated before any result: with about 31 trials and 227
months, SR0 is about 0.14 a month (0.48 a year), so passing needs a hedged
portfolio Sharpe of roughly 0.85 a year or more over 2006 to 2024. That bar is
high, and it is high because batch 1 already spent 24 trials.

**B2, 2026-10-09: D6 failed; ETF tests must pass on both ETF sources.** Written
after the data check ran on the purchased data and before any batch 2 test.
Result: D1 99.995%, D2 all 326 delisted members present (Lehman and Washington
Mutual to $0.08 and $0.06), D3 median correlation with Yahoo 0.99998 over 607
stocks, D4 clean, D5 499 to 507 members every day, F1 99.4%. D6 failed: the
lowest ETF correlations were XLV 0.984 and XLP 0.985 (threshold 0.999).

Diagnosis: the two vendors disagree by more than 1% on about 0.3% of days for
some sector SPDRs, bunched in September to November 2008, plus a handful of
other days (for example a Sharadar spike-and-reversal on XLV, 2014-08-08/11).
Adjudicated against a third source, the median same-day return of the S&P 500
stocks in that sector from Sharadar's stock table (which passed D3): on 109
disagreement days Yahoo was closer 59 times and Sharadar 50 times. Neither
ETF feed is reliably right on those days; this is vendor noise, not a
plumbing error (SPY matches at 1.0000).

Response, chosen so that nothing gets easier:
* No threshold is changed and D6 stays recorded as FAILED.
* D6 concerns ETF prices only. No stock hypothesis (H5, H6, H8) uses ETF
  prices; they need D1 to D5 and F1, all of which passed.
* The ETF hypotheses (H7, H9) are now run on BOTH the Yahoo and the Sharadar
  ETF series and must pass on both, the same way stock hypotheses must pass
  under both delisting policies. One ledger row per variant, scored on the
  worse of the two.

**B3, 2026-10-09: batch 1 stock hypotheses re-run on the Sharadar data.**
Written after batch 2 closed and before any batch 1 hypothesis has been run on
Sharadar data. Batch 1's H1 (oversold bounce), H2 (pairs) and H4 (weekly
reversal) ran only on free Yahoo data, which is missing about 20% of
member-days, and were closed under A3 on the argument that the missing names
would have flattered them. That argument was never measured. This amendment
measures it. H3 is not re-run: it trades ETFs, which have no delisting gap.

*Trials.* Eight new research variants, one per batch 1 stock variant:
H1.a.S, H1.b.S, H1.c.S, H2.a.S, H2.b.S, H2.c.S, H4.a.S, H4.b.S. Their parameters
are the registered batch 1 parameters (A2 and A4 included) plus
`"data": "sharadar"`. Each is one ledger trial and counts toward the DSR
hurdle of everything after it (about 39 trials by the end).

*Data.* Sharadar stock prices, membership and sectors, gated by the batch 2
data check (D1 to D5 passed). The SPY series used by H1's market filter and
H2's volatility feature comes from Sharadar's fund prices; SPY agreed with
Yahoo at a correlation of 1.0000 in D6.

*Two operational details the new data forces, fixed now:*
* Sectors. Sharadar labels every name, including those that left the index,
  so the A2 rule (assign by return correlation) applies only to the few names
  it does not label. Sharadar's sector is the last known one: the same mild
  lookahead batch 1 already disclosed.
* H1 at a delisting. The triple-barrier labeler drops any event whose 14-day
  expiry falls beyond the end of a stock's price history. On Yahoo this almost
  never happened, because delisted names were absent. On Sharadar it would
  silently drop trades opened shortly before a delisting, which is exactly the
  bias this re-run exists to remove. For a stock whose prices end before the
  end of the research window, the expiry is therefore set to its last close
  (exit at the last close, the batch 2 rule). H2 and H4 already exit at the
  last close.

*Gate.* Batch 1's gate, unchanged (event-level DSR at the effective sample
size, hurdle from every ledger trial). B1's portfolio DSR is not used. A
variant that passes under the last-close exit must also pass with
performance-related delistings returning -30% from the last close (the
batch 2 sensitivity) before it counts; that second run is made only if
needed, logged as its own row, and the worse verdict stands.

*What follows.* If any variant passes both, the best by DSR goes to the
holdout under batch 1 rule 3 (one look), then paper trading. If none passes,
the batch 1 closure is confirmed by measurement and the program stays closed.

*B3 result, 2026-10-09 (ledger rows 32 to 39): all 8 FAIL.* Hedged mean per
trade before costs, free data then Sharadar: H1.a +0.110% then +0.064%;
H1.c -0.041% then -0.117%; H2.a +0.074% then -0.311%; H2.c -0.014% then
-0.162%; H4.a +0.084% then +0.095%; H4.b +0.050% then +0.066%. The A3 argument
held for the oversold bounce and pairs, which got worse once delisted names
were included. It did not hold for weekly reversal, which got slightly better,
but its best case (+0.095%, t 2.09 before costs) is still well below the
0.17% round-trip cost, so net results stay negative. The only positive net
mean was H1.b.S (+0.023%, t 1.14, 664 trades), far from the gate. No variant
passed under the last-close exit, so the -30% delisting sensitivity was not
needed. The batch 1 closure is now measured, not argued; the program stays
closed and the holdout remains unseen.
