# Quant lab

A research lab for testing trading ideas on US stocks, ETFs and index futures. It is built so that an idea only passes if it beats a benchmark after trading costs, and after paying for the number of ideas that were tried.

Ten hypotheses (20 pre-registered variants) went through it in October 2026. None passed, and the locked holdout was never opened. The tooling and the record of how each idea failed are what this repo is for.

## Results

| | Idea | Data | Verdict |
|---|---|---|---|
| H1 | Oversold bounce: RSI entries filtered by SPY's trend | S&P 500, point-in-time, daily | FAIL |
| H2 | Same-sector pairs: Johansen test, Kalman hedge ratio, OU half-life | S&P 500, daily | FAIL |
| H3 | ETF direction with the full ML engine (triple barrier, meta-labels, CPCV) | 25 liquid ETFs, daily | FAIL |
| H4 | Weekly reversal: buy last week's losers, short its winners | S&P 500, daily | FAIL |
| H5 | 12-1 momentum | S&P 500, survivorship-free | FAIL |
| H6 | Low volatility, beta-hedged | S&P 500, survivorship-free | FAIL (closest: t = +2.41, deflated Sharpe 0.64 against a 0.95 bar) |
| H7 | ETF trend following vs buy and hold | 25 ETFs | FAIL |
| H8 | Quality (gross profitability) | S&P 500 fundamentals | FAIL |
| H9 | Sector rotation | Sector SPDRs | FAIL |
| H10 | A popular "smart money concepts" intraday setup | ES and NQ futures, 1-minute | FAIL (no signal even before costs) |

Every run is in `research_log/trials.jsonl` (41 scored runs, including logged re-runs) and summarised in `research_log/summary.md`.

**The gate**, the same for every idea: at least 100 traded events, an effective sample size of 30, a clustered t-stat of 2 or more, a deflated Sharpe ratio of 0.95 or more, and no single ticker carrying more than 25% of the result. Passing ideas would then have had one look at the holdout (probabilistic Sharpe 0.9 or more) before any paper trading.

## How it works

**Pre-registration.** Each batch of hypotheses has its rules, parameters, data, costs and pass bar written down and committed before any of its data was downloaded (`PREREGISTRATION.md`, `PREREGISTRATION_BATCH2.md`, `PREREGISTRATION_ICT.md`, machine-readable copy in `config/preregistration.json`). Changes after the fact are logged as numbered amendments at the bottom of each file.

**Point-in-time data and a locked holdout.** Stock universes use index membership as of each date, not today's list. Data from January 2025 to September 2026 is the holdout, and the data store refuses to read it during research.

**One scoring rule.** Each trade is scored as position times (stock return minus the equal-weight basket return), minus round-trip costs. A zero-cost version is reported next to every net result, which separates "no signal" from "a signal too small to pay for".

**A trial ledger that counts everything.** Every scored run is appended to a hash-chained ledger. The deflated Sharpe ratio reads its trial count from there, so re-running a variant raises the bar for every later result, and the ledger refuses to score a variant whose parameters differ from the pre-registration.

**The engine** (`src/quantsys`) follows Marcos López de Prado's *Advances in Financial Machine Learning*: dollar bars, fractional differentiation, CUSUM event filters, triple-barrier labels, an XGBoost primary model with a calibrated meta-model, fractional Kelly sizing, Johansen/Kalman/OU estimators for pairs, and combinatorial purged cross-validation with probabilistic and deflated Sharpe ratios. It was checked first on synthetic data with no edge in it, where it correctly certified nothing (deflated Sharpe 0.000). Design notes are in `docs/ENGINE.md`.

## What I took from it

- Reporting the zero-cost result next to the net one made it obvious which ideas had nothing to find and which were simply too expensive to trade.
- Moving from free daily data to survivorship-free data changed results enough to matter, so data quality has to be settled before any test.
- A pre-registration only holds if the tooling enforces it. The ledger and the holdout lock did more than good intentions would have.

## Layout

```
PREREGISTRATION*.md       the three pre-registered batches, their amendments and results
config/                   research settings and the machine-readable pre-registration
hypotheses/               one script per hypothesis, plus run_research.py
research_log/             the trial ledger, run logs and the results summary
src/quantsys/             the engine (data, features, labeling, models, sizing, statarb, backtest, research)
tests/                    smoke, research-layer and uniqueness tests
fetch_data.py             downloads the free daily data (Yahoo, dated S&P 500 lists)
ingest_sharadar.py        loads Sharadar bulk files (licensed, not included)
fetch_intraday.py         downloads Databento futures minute bars (licensed, not included)
data_check*.py            data acceptance checks that must pass before a batch runs
tier1_screener.py, bridge_*.py, walkthrough.py, screen_diagnostics.py
                          early exploratory scripts from before the pre-registered program
```

## Running it

```
pip install -e ".[fetch,dev]"
python tests/test_smoke.py                     # end-to-end check on synthetic data
python hypotheses/run_research.py --dry-run    # every variant on synthetic data
python hypotheses/run_research.py --summary    # print the ledger table
```

Real runs need data in `data/`, which is not in this repo. Yahoo data can be re-created with `fetch_data.py`. Sharadar and Databento data are licensed and are not redistributed; the trade logs in `research_log/` hold only trade timings and results in R, not prices.

Built with Python, pandas, NumPy, SciPy, statsmodels, arch, scikit-learn and XGBoost, using Claude Code for implementation.

Research software, not investment advice.
