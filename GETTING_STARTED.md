# Getting started with `quant/`

A practical operating guide. Read this once, then live in `walkthrough.py`.

---

## First, the thing that confuses everyone

**There are two completely separate programs in this folder.** They do not
import each other. They do not share data. Nothing currently connects them.

| | `tier1_screener.py` | `src/quantsys/` |
|---|---|---|
| What it is | A daily stock screener | The research engine |
| Needs internet | **Yes** (Wikipedia + Yahoo) | **No** |
| Needs paid data | No | Not yet |
| Input | The S&P 500 | A tick tape |
| Output | 20 tickers in `watchlist.txt` | A statistical verdict |
| Status | Committed to git, works | Untracked, all 5 modules done |

Start with the **engine**, not the screener. The engine runs offline, teaches
you the concepts, and is where all the actual value is. The screener is a
30-line idea that just picks volatile oversold names.

---

## Step 1 — Install the package (once)

Open PowerShell in the `quant` folder:

```powershell
cd $HOME\OneDrive\Documents\quant
py -m pip install -e .
```

`-e` means "editable": Python reads the code from `src/` where it sits, so
your edits take effect immediately with no reinstall. This is what makes
`import quantsys` work from any directory.

Verify:

```powershell
py -c "import quantsys; print(quantsys.__version__)"
```

You should see `0.1.0`.

---

## Step 2 — Run the test suite. This is your "does it work" button

```powershell
py tests\test_smoke.py
```

Takes a minute or two. **This is the single most important command in the
repo** and the one to re-run after every change you make.

It is not really a unit test. It builds a fake market with no predictable
pattern in it, runs the entire pipeline over it, and then checks that the
system correctly concludes **"there is nothing here."**

The last line should be `ALL TESTS PASSED`. Things worth reading in the output:

```
[cpcv]   15/15 splits leak-free
[dsr]    hurdle SR0 = 0.4335, FINAL DSR = 0.000
[verdict] dual-model engine runs leak-free end to end
```

`DSR = 0.000` is the **good** result. If that number ever comes back high,
something is leaking future information into the model, and every result you
get afterwards is fiction. That is the whole point of the test.

I ran this and it passes on current pandas 3.0.2 / numpy 2.4.4 /
scikit-learn 1.8.0, so a fresh install should be fine.

---

## Step 3 — Run the walkthrough. This is where you actually learn it

```powershell
py walkthrough.py
```

Same pipeline as the test suite, but it stops at each of the 10 stages and
shows you what went in and what came out, with an explanation of *why* that
stage exists. Run one section at a time by passing a number:

```powershell
py walkthrough.py 3      # stages 1-3 only, then stop
```

Then **open the file and start changing numbers.** The four marked at the
bottom are the ones worth playing with first. Re-run after each change and
watch what moves.

---

## The pipeline in one screen

```
generate_ticks()          raw trades          <- swap this for real data later
      |
dollar_bars()             2,098 bars          cut by dollar volume, not by clock
      |
frac_diff_ffd()           features            stationary but keeps memory
ewma_volatility()         the unit            everything below is in sigmas
      |
cusum_filter()            209 events          only predict when something happened
      |
get_events() / get_bins() labels              which barrier hit first: +1 / -1 / 0
      |
CombinatorialPurgedCV     15 splits           purge + embargo = no leakage
      |
AlphaEngine               side, p, size       direction, conviction, then Kelly
      |
deflated_sharpe_ratio()   DSR                 the only number you should believe
```

---

## What to read, in order

1. `src/quantsys/data/bars.py` — why not 5-minute bars
2. `src/quantsys/labeling/triple_barrier.py` — the labeling idea, the core of it
3. `src/quantsys/backtest/module_5_validation.py` — purging, embargo, DSR
4. `src/quantsys/models/alpha_engine.py` — the two-model split

Every file opens with a long docstring explaining the reasoning, not just the
mechanics. They are genuinely worth reading top to bottom.

---

## The five rules you must not break

From the README, and they are not negotiable — each one is a way to
accidentally make a broken strategy look profitable:

1. Fit `d*` on training data only, then freeze it.
2. Volatility is point-in-time. Forecasts only, never fitted values read backward.
3. Bars stamped at close time, labels at barrier-touch time.
4. Events whose barrier extends past the end of your data get **dropped**, not clamped.
5. Report DSR with the **true** trial count — every parameter you tried counts.

Rule 5 is the one people cheat on. If you run the walkthrough twenty times
tweaking thresholds, that is twenty trials, and the DSR hurdle rises
accordingly. Keep a log.

---

## Step 4 — The screener (separate track, needs internet)

It has dependencies that are **not** in `pyproject.toml`:

```powershell
py -m pip install yfinance lxml requests
py tier1_screener.py
```

It scrapes the current S&P 500 list, pulls 6 months of daily closes, checks
whether SPY is above its 20-day average, keeps names with RSI below 35 (or
above 65 in a downtrend), ranks them by volatility and writes the top 20 to
`watchlist.txt`.

Note this **must run on your own machine**. Our cloud session is firewalled to
package registries only — no Yahoo, no Wikipedia — so I cannot run it for you
from here.

One caveat to be aware of: it uses *today's* index membership, which is fine
for a live daily screen but would be survivorship bias if it ever fed a
backtest.

---

## Known gaps

- **`quantsys` is not in git.** Only the screener has ever been committed. Five
  modules of work are untracked. Worth fixing before anything else.
- No `.gitignore` yet, and `config/` is meant to hold API keys.
- Nothing consumes `watchlist.txt`. The screener-to-engine bridge is unbuilt.
- The engine has only ever seen synthetic data. Real data is the next frontier.
