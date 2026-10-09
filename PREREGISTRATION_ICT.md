# Pre-registration H10: TJR "Smart Money Concepts" setup on index futures

**Status: CLOSED 2026-10-09.** Both variants failed the gate on both
instruments (ledger rows 40 and 41). No variant reaches the holdout, which
was never downloaded. See "Result" at the end.

**Registered 2026-10-09, before any intraday data was purchased, downloaded or
viewed for this program.** Machine-readable spec: `config/preregistration.json`
(hypothesis H10, variants H10.a and H10.b). The trial ledger refuses any
variant whose parameters differ from it.

## What is being tested

The setup as TJR Trades (Tyler J. Riches) states it in a transcript:

> "All you're going to look for is a high time frame liquidity sweep followed
> by a five minute break of structure or a five minute inverse fair value gap.
> And then from there you're going to look for a five minute continuation fair
> value gap, equilibrium getting filled, then a one minute inverse fair value
> gap, or a one minute break of structure. And then just target other high
> time frame draws on liquidity."

Public descriptions of his trading say he trades E-mini S&P 500 (ES) and
E-mini Nasdaq-100 (NQ) futures around the 09:30 ET cash open. Both are tested.

The method is taught as discretionary, judged by eye. Every judgment call is
turned into a fixed rule below. There are dozens of reasonable ways to define
each term; this file picks one for each, before any data, and the choice is
not revisited after results. A changed definition is a new variant, a new
ledger trial, and an amendment logged at the bottom of this file.

## Why this exists, and the honest prior

Batches 1 and 2 closed with all 39 ledger trials failing, and batch 2 said
"no batch 3 of similar ideas". This is not a similar idea: it is intraday,
on futures, with a different cost structure and no overlap with the daily
stock and ETF signals already tested. It is still charged for all of them:
the deflated Sharpe hurdle counts every trial on the ledger, so it starts
at N = 40 for H10.a and 41 for H10.b.

Stated prior, before any data: there is no peer-reviewed evidence that
ICT / Smart Money Concepts patterns predict index futures returns. The
expected result is a FAIL, most likely because a 1-minute entry with a tight
stop makes fixed costs a large fraction of each trade's risk. The test is
worth running because it is cheap, the rules are concrete enough to write
down, and a FAIL is a useful answer.

Disclosure of prior exposure: Luis has read the transcript above and public
summaries of TJR's method. No backtest of any version of this setup has been
run by this project on any data. Casual viewing of ES or NQ charts in normal
life cannot be ruled out and is disclosed here.

## Data

| | |
|---|---|
| Source (primary) | Databento, dataset GLBX.MDP3 (CME Globex), schema `ohlcv-1m` |
| Symbols | `ES.v.0` and `NQ.v.0`: each day, the outright contract with the highest volume on the previous trading day, unadjusted prices |
| Fallback source | FirstRate Data ES and NQ 1-minute files, individual contracts, with the same previous-day-volume contract choice made in our code |
| Calibration sample | trading days 2010-06-07 to 2010-12-31 (see "Calibration") |
| Research window | trading days 2011-01-03 to 2024-12-31 |
| **Holdout (locked)** | trading days 2025-01-01 to 2026-09-30. **Not downloaded** until the one holdout look. |
| Storage | `data/intraday/` (git-ignored, vendor licence: never commit or share) |

The holdout lock here is physical: holdout dates are not requested from the
vendor until a variant has passed research. The download script refuses any
end date after 2024-12-31 unless called with the holdout flag, which the
ledger permits once per hypothesis.

### Data acceptance check (must pass before any research run)

* **I1 coverage**: at least 99% of the 390 RTH minutes (09:30 to 15:59 ET) on
  each instrument's trading days in the research window have a 1-minute bar.
* **I2 hygiene**: no duplicate timestamps; all prices positive and on the
  0.25 tick grid; high >= max(open, close) and low <= min(open, close).
* **I3 agreement**: the 09:30 to 16:00 ET return of ES correlates at least 0.98
  with SPY's open-to-close return, and NQ with QQQ's, using the Sharadar fund
  prices already on disk, 2011 to 2024.
* **I4 rolls**: between 3 and 6 contract changes per instrument per calendar year.

If any check fails, no test runs. The fix is plumbing or another vendor, never
a change to a rule.

## Clock and bars

* All times are US Eastern (America/New_York), daylight saving aware.
* Trading day d runs from 18:00 ET on the previous calendar day to 17:00 ET on
  day d. Days whose RTH session closes before 16:00 ET (CME early closes) are
  skipped entirely.
* 1-minute bars are stamped at their open. Minutes with no trades have no bar
  and are not filled in.
* 5-minute bars are built from 1-minute bars over [hh:mm, hh:mm+5) with mm a
  multiple of 5. 1-hour bars over [hh:00, hh+1:00). A higher-timeframe bar
  exists if any 1-minute bar inside it exists.
* A bar is usable only after its end time. Every decision at time t uses only
  bars that ended by t.
* Tick = 0.25 index points for both instruments.
* ATR14 of a timeframe at bar i = simple mean of the true range of the 14
  bars of that timeframe ending just before bar i.

## Definitions

All definitions are written for the **bullish** (long) case. The bearish
(short) case is the exact mirror: highs and lows swap, above and below swap.

**D1 Liquidity levels.** For day d, from the contract traded on day d:

| Level | Window |
|---|---|
| PDH / PDL | high / low of the previous trading day, 18:00 to 17:00 |
| Asia high / low | 20:00 to 23:59 ET on the evening that opens day d |
| London high / low | 02:00 to 04:59 ET on day d |
| 1H swing highs / lows | on 1-hour bars of the previous 5 trading days through 09:00 ET on day d: a swing high is a bar whose high is strictly greater than the highs of the 3 bars before it and the 3 bars after it; a swing low is the mirror |

High-type levels: PDH, Asia high, London high, 1H swing highs. Low-type: the
mirrors. A level is established at the end of its window (for a swing, when
its third following bar ends). A level is **intact** at time t if no 1-minute
bar between its establishment and t traded 1 tick or more beyond it.

**D2 Swing points (5m and 1m).** A swing high is a bar whose high is strictly
greater than the highs of the 2 bars before and the 2 bars after it. It is
confirmed, and usable, only once the second following bar has ended. Swing
lows mirror.

**D3 Fair value gap (FVG).** Three consecutive bars i, i+1, i+2 of one
timeframe. Bullish FVG: high(i) < low(i+2); the gap is [high(i), low(i+2)].
Bearish FVG: low(i) > high(i+2); the gap is [high(i+2), low(i)]. The gap must be
at least max(1 tick, 0.10 x ATR14 of that timeframe at bar i).

**D4 Equilibrium.** The midpoint of a fair value gap.

**D5 Setup window and limits.** The sweep bar (S1) must start between 09:30
and 10:55 ET. Entry must happen before 11:30 ET. Any open trade is closed at
15:55 ET. At most **one trade per instrument per day**: the first setup to
reach an entry takes the day; all other candidate setups that day are dropped.

## The setup, step by step

**S1 High-timeframe liquidity sweep.** A 5-minute bar B_s whose low is at
least 1 tick below an intact low-type level L, and the close of B_s or of
either of the next two 5-minute bars is above L (back inside within 15
minutes). Sweep extreme X = the lowest low from B_s through the close-back
bar. T_s = end of the close-back bar. If a 1-minute low trades below X at
any time before entry, the setup is void.

**S2 Five-minute confirmation**, by a 5-minute bar ending no later than T_s +
60 minutes, whichever of these comes first:
* *5m break of structure*: a 5-minute bar closes above the high of the most
  recent confirmed 5-minute swing high whose bar started before the bar
  containing X and within the 4 hours before it.
* *5m inverse FVG*: a bearish 5-minute FVG whose third bar ended no later than
  the end of the bar containing X, started within the 4 hours before X, and
  had no 5-minute close above its top before T_s; then a 5-minute bar after
  T_s closes above its top.

T_c = end of the confirming bar. The route taken (BOS or IFVG) is recorded.

**S3 Five-minute continuation FVG.** The first bullish 5-minute FVG whose
middle bar starts at or after the start of the bar containing X, whose third
bar ends no later than T_c + 30 minutes, and which is still valid at
T_0 = max(end of its third bar, T_c). Valid means no 5-minute bar has closed
below its bottom. E = its equilibrium (D4).

**S4 Equilibrium filled.** Between T_0 and T_0 + 60 minutes, a 1-minute bar
trades at or below E. T_e = end of that bar. The setup is void if, before
that, a 5-minute bar closes below the FVG's bottom.

**S5a One-minute trigger (variant H10.a only).** Between T_e and T_e + 30
minutes, whichever comes first:
* *1m break of structure*: a 1-minute bar closes above the high of the most
  recent confirmed 1-minute swing high whose bar started at or after
  T_0 minus 30 minutes and before the bar holding the pullback low P (below).
* *1m inverse FVG*: a bearish 1-minute FVG whose three bars all lie between
  T_0 minus 30 minutes and the trigger bar, with no 1-minute close above its
  top before the trigger, and then a 1-minute bar closes above its top.

P = the lowest 1-minute low from T_0 through the trigger bar. The setup is
void if a 5-minute bar closes below the FVG's bottom before the trigger.

## Entries, stops, targets

**H10.a, one-minute entry.** Market order at the open of the 1-minute bar
after the trigger bar. Stop = P minus 1 tick. If that is closer than 4 ticks
to the entry price, the stop is placed 4 ticks from entry.

**H10.b, five-minute equilibrium entry (no 1-minute trigger).** A limit buy at
E, working from T_0 until T_0 + 60 minutes or 11:30 ET, whichever is first.
Filled only if a 1-minute bar trades at least 1 tick below E (trade-through
rule for queue position); fill price E. Stop = X minus 1 tick. S4 is the
fill itself.

**Target, both variants.** R = entry price minus stop price. The target is the
nearest intact high-type level (D1), as of the entry time, at or above
entry + 1.0 x R. If no such level exists, the trade is not taken. The target
is a resting limit, filled only when a 1-minute high trades at least 1 tick
above it; fill at the target price.

**Exits.** First of: stop (a 1-minute low at or below the stop), target (as
above), or 15:55 ET (market at the open of the 15:55 bar). The entry bar is
checked for stop and target too. If a single 1-minute bar touches both the
stop and the target, the stop is assumed to have filled first.

## Costs

Scored on **micro contracts** (MNQ, MES), because that is what an account of
Luis's size would trade. Prices come from NQ and ES; micro contracts track
them exactly and MNQ/MES history only starts in 2019.

| | MNQ | MES |
|---|---|---|
| Point value | $2 | $5 |
| Tick value | $0.50 | $1.25 |
| Commission and fees, round turn | $1.50 | $1.50 |

Slippage: 1 tick against us on every market fill (H10.a entry, every stop
exit, every 15:55 exit). Limit fills (H10.b entry, all targets) get no
slippage but need the trade-through described above.

Sensitivities reported beside the verdict, never instead of it: E-mini costs
(NQ $20/point, ES $50/point, $6.00 round turn), 2 ticks of slippage per market
fill, and zero cost.

## Scoring

Each trade is scored in **R**, the planned risk:

    net R = [ (exit fill - entry fill) x side x point value - commission ]
            / [ |entry fill - stop| x point value ]

Fills include slippage; the stop in the denominator is the planned stop price.
Position size is a fixed fraction of equity at risk per trade (fractional
contracts allowed in research; rounding to whole micros is a paper-trading
question).

Mapping to the existing harness (`Experiment`): each trade is an event with
`ret` = 0.01 x gross R (before costs), `cost` = 0.01 x the R lost to costs,
`bench` = 0, `group` = calendar month. No hedge: this is a single-instrument
intraday trade, and the zero-cost and long/short splits below show how much
comes from market drift.

**Gate (unchanged from batch 1, applied per instrument):** net mean R > 0;
clustered t (calendar week) >= 2.0; DSR >= 0.95 at the effective sample size
against a hurdle built from every research trial on the ledger; ESS >= 30;
at least 100 trades; no calendar month above 25% of absolute net P&L.

**A variant must pass on both NQ and ES.** One ledger row per variant, scored
on the instrument with the lower DSR (the B2 rule). Trial budget: **2**
(H10.a, H10.b). After both, the ledger holds 41 research trials.

**Diagnostics, reported with every run, never part of the verdict:** trades
per year; win rate; mean and median R; share of exits by stop, target and
time; long versus short; BOS versus IFVG route; results by year; and a
placebo in which each trade keeps its entry time, stop distance and target
distance but takes a coin-flip side (fixed seed 20261009). If the strategy
does no better than its placebo, the setup is not choosing direction.

## Before any real data: machinery checks

1. **Random walk**: synthetic 1-minute paths with no edge, run through the
   whole pipeline against a throwaway ledger. Expected: zero-cost mean R near
   0, net mean near minus the average cost in R.
2. **Planted setup**: a hand-built synthetic day containing one textbook long
   setup and one textbook short. The detector must find both and produce the
   hand-computed entry, stop and target, for both variants.

Neither consumes a trial.

## Calibration sample

Trading days 2010-06-07 to 2010-12-31 are outside both the research window
and the holdout. They are used for one thing: drawing at least 30 detected
setups as charts, with levels, swings, gaps and fills marked, so Luis can
check by eye that the code does what the text says and that the marks look
like what TJR would draw. **No P&L, R, win rate or other outcome is computed
or shown for the calibration sample.**

A bug fix (the code does not do what this file says) is allowed and logged in
git. A change to what this file says is an amendment, gets a new variant id,
counts as a trial, and must be registered before any research run.

## What happens next, decided now

1. Both variants run in research. Each is one ledger trial.
2. If neither passes on both instruments, H10 closes without touching the
   holdout.
3. If one or both pass, the one with the higher worse-instrument DSR goes to
   the holdout: holdout data is downloaded then, and the variant passes if net
   mean R > 0 and PSR >= 0.90 on both instruments. One look only.
4. A holdout pass goes to 8 to 12 weeks of paper trading on MNQ and MES, with
   every signal logged before its outcome is known. It must stay net positive
   and inside the research distribution before any real money.

## Known limits

* **Mechanical is not discretionary.** A FAIL means this written-down reading
  has no edge after costs. It cannot rule out that TJR's judgment adds
  something, but judgment that cannot be written down cannot be tested or
  automated either, and that is also an answer.
* **One-minute OHLC bars hide the order of events inside a minute.** The
  stop-first rule and the trade-through rule both lean against the strategy.
* **Slippage at the open** can exceed 1 tick, especially on news days; the
  2-tick sensitivity shows how much that matters.
* **Volatility regime.** 2011 to 2024 includes quiet years and 2020; the
  holdout includes the April 2025 sell-off. Results by year are reported.
* **Level choice.** The six level types in D1 are a common ICT set, not
  necessarily TJR's exact one. Adding or dropping a type is a new variant.

## Amendments

**I-A1, 2026-10-09: days the vendor flags as degraded.** Written after the
research download finished and before any intraday file was opened or read
by any code. The download warned that Databento marks some days of the
GLBX.MDP3 dataset as "degraded" (data available, but possibly incomplete or
incorrect; the first three listed were 2014-06-11 to 2014-06-13). This file
did not say what to do with such days. Rule, fixed now:

* Databento's per-day condition list for the download period is saved to
  `data/intraday/conditions_research.json` (free metadata call).
* Every trading day whose condition is anything other than `available` is
  excluded from the calibration sample, the research window and the
  acceptance checks, for both instruments. So is the next trading day, since
  its previous-day high and low would come from the flagged day.
* The number of excluded days is reported with every run. If more than 2% of
  research-window trading days are excluded, that is reported as a data
  limitation in the result.

This is a data rule decided before any data was read; no definition,
parameter or threshold of H10 changes, so it is not a trial.

Implementation note: Databento flags UTC calendar dates, while a CME trading
day starts the evening before (22:00 or 23:00 UTC). A trading day is treated
as flagged if either UTC date it overlaps is flagged; then it and the next
trading day are excluded. Result: 44 of 3,492 research-window sessions
(1.26%).

**I-A2, 2026-10-09: vendor gap on 2014-12-31.** Found by the acceptance check,
which computes coverage, hygiene, ETF agreement and roll counts and nothing
about the strategy. The check passed (I1 coverage 99.97% for both
instruments, I2 clean, I3 correlation 0.993 for ES with SPY and 0.997 for NQ
with QQQ, I4 four rolls every year). One session, 2014-12-31, has no bars at
all for ES or NQ although Databento labels the date "available". The day
after it would otherwise take its previous-day high and low from 2014-12-30.
Rule: any full session with no RTH bars in either instrument is a vendor gap,
and it and the next session are excluded exactly like I-A1 days. I1 is
computed before this exclusion, so the gap still counts against coverage.
Total excluded: 46 research sessions (1.32%). Not a trial: no definition,
parameter or threshold changes. Also noted and kept: four March 2020
sessions miss about 14 RTH minutes each; these are the market-wide circuit
breaker halts, not data errors.

**I-A3, 2026-10-09: H10.b limit price on the tick grid.** Found in the
calibration review (below). When the continuation gap is an odd number of
ticks wide, its midpoint E falls between two ticks (for example 1852.875),
and "fill price E" is not a price that can trade. Rule: the H10.b limit is
placed at E rounded to the next tick toward the market (up for a long, down
for a short), the slightly worse price; the trade-through rule then applies
to that limit. H10.a is unchanged: "a 1-minute bar trades at or below E"
means the same whether E is rounded or not. Not a trial: it makes the
registered rule executable and moves no threshold in the strategy's favour.

**Calibration review, 2026-10-09 (procedure note, not a trial).** The
review described under "Calibration" was planned as a visual check by Luis
against how TJR marks charts. Luis has only the transcript, not TJR's
charts, so that half of the check cannot be done by anyone here and remains
a stated limitation ("Mechanical is not discretionary"). The rules-versus-
code half was done by Claude: setups in the calibration sample were detected
(H10.a: 4, H10.b: 15, both instruments, 145 sessions) and drawn with every
rule's mark labelled, each chart ending at the entry bar so no outcome was
shown. Six charts (four H10.a, two H10.b, longs and shorts) were traced step
by step against S1 to S5 and the entry, stop and target rules; all matched
the text. The only defect found is fixed by I-A3. No P&L, R or win rate was
computed for the calibration sample.

Observation stated before the research run, from setup counts only (counts
are not outcomes): H10.a found about 2 setups per instrument per 145
sessions. At that rate the research window would give roughly 50 trades per
instrument, below the gate's minimum of 100, which would fail H10.a on that
check regardless of results. This is reported now so it cannot be read as
an excuse afterwards.

## Result, 2026-10-09 (ledger rows 40 and 41)

Research window 2011-01-03 to 2024-12-31, 3,446 usable sessions per
instrument, micro-contract costs. Net mean is in R per trade.

| | trades | win rate | gross R | cost R | net R | t (net) | DSR | placebo net R | verdict |
|---|---|---|---|---|---|---|---|---|---|
| H10.a NQ | 130 | 19% | -0.17 | 0.23 | -0.40 | -2.64 | 0.001 | -0.16 | FAIL |
| H10.a ES | 91 | 27% | +0.09 | 0.28 | -0.19 | -0.95 | 0.058 | -0.13 | FAIL |
| H10.b NQ | 263 | 35% | -0.04 | 0.08 | -0.12 | -1.49 | 0.001 | +0.12 | FAIL |
| H10.b ES | 165 | 35% | +0.03 | 0.10 | -0.08 | -0.64 | 0.030 | -0.27 | FAIL |

What it says:

* **No signal before costs.** Zero-cost results are within noise of zero
  for all four (t between -1.14 and +0.47). The setup does not pick
  direction or timing better than chance in this data.
* **Costs then make it negative.** The 1-minute entry (H10.a) has tight
  stops (median 6.75 NQ points, 3.25 ES points), so fixed costs take 0.23 to
  0.28 R per trade. H10.b's wider stops cut costs to about 0.1 R, but there
  was nothing underneath to keep.
* **The placebo does as well or better in three of four cases.** Keeping each
  trade's time, stop and target but flipping a coin for direction gave a
  better result for H10.a on NQ and ES and for H10.b on NQ. Only H10.b on ES
  beat its placebo, and that variant was still negative.
* **No regime or cost assumption rescues it.** No variant is positive in
  more than 5 of the 14 years; the best stretch (H10.b on ES, 2020 to 2022)
  is followed by losing years. With E-mini costs (cheaper per point) all
  four results are still negative, and with no costs at all two of four are
  slightly positive and none is distinguishable from zero.
* **H10.a on NQ is reliably negative** (t -2.64), the only result here
  distinguishable from zero, and in the losing direction.

Correction to the pre-run observation above: it predicted about 50 H10.a
trades per instrument from the calibration sample. The research window gave
130 (NQ) and 91 (ES), so the trade-count check did not decide H10.a; the
returns did. The calibration sample (June to December 2010) simply had
fewer setups than later years.

Per the plan decided in advance, H10 closes without touching the holdout.
This tests one written reading of the transcript; it cannot rule out that
TJR's discretion adds something, but nothing in a mechanical version of his
stated rules earned money before or after costs over 14 years of ES and NQ.
