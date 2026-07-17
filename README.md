# quantsys — Capacity-Constrained Quantitative Trading Engine

An institutional-grade research and trading stack built on Marcos López de
Prado's *Advances in Financial Machine Learning*. No latency arms race:
the edge is rigorous feature engineering, leak-proof validation, and
meta-labeled position sizing on multi-hour/multi-day horizons.

## Directory structure

```
quant/
├── pyproject.toml              # deps: numpy, pandas, statsmodels, arch, sklearn, xgboost
├── config/                     # instrument specs, barrier params, API keys (never committed)
├── data/
│   ├── raw/                    # vendor tick/MBO dumps (Databento / Polygon.io)
│   └── processed/              # bars, features, labels (parquet)
├── notebooks/                  # research only — nothing in here ships
├── src/quantsys/
│   ├── data/                   # MODULE 1a  ✅ implemented
│   │   └── bars.py             #   tick/volume/dollar/dynamic-dollar bars (vectorized)
│   ├── features/               # MODULE 1b  ✅ implemented
│   │   └── fracdiff.py         #   FFD fractional differentiation + minimal-d* search
│   ├── labeling/               # MODULE 2   ✅ implemented
│   │   ├── volatility.py       #   point-in-time EWMA + expanding-refit GARCH(1,1)
│   │   ├── filters.py          #   symmetric CUSUM event filter (vol-adaptive)
│   │   └── triple_barrier.py   #   triple-barrier labels, directional + meta modes
│   ├── models/                 # MODULE 2b  ⏳ XGBoost / LSTM primary models
│   ├── sizing/                 # MODULE 3   ⏳ meta-labeling RF, fractional Kelly, risk parity
│   ├── statarb/                # MODULE 4   ⏳ Johansen, OU half-life, Kalman hedge ratios
│   └── backtest/               # MODULE 5   ⏳ PurgedKFold, CPCV, PSR/DSR
└── tests/
    └── test_smoke.py           # end-to-end synthetic pipeline test (passing)
```

Each ⏳ package's `__init__.py` documents its planned components and
interface contracts.

## Pipeline flow

```
ticks ─▶ dollar bars ─▶ FFD features ─┐
              │                       ├─▶ primary model (direction)
              ├─▶ EWMA/GARCH vol ─┐   │         │
              └─▶ CUSUM events ───┴─▶ triple barrier ─▶ meta-labels
                                                │              │
                                     directional labels   meta model P(correct)
                                                               │
                                              fractional Kelly ─▶ risk parity ─▶ orders
```

## Quick start

```powershell
py -m pip install -e .
py tests\test_smoke.py
```

```python
from quantsys.data import dollar_bars
from quantsys.features import frac_diff_ffd, find_min_ffd_order
from quantsys.labeling import (ewma_volatility, cusum_filter,
                               add_vertical_barrier, get_events, get_bins)

bars  = dollar_bars(ticks, dollars_per_bar=adv_dollars / 50)
d_star, diag = find_min_ffd_order(np.log(bars["close"]))   # TRAIN window only!
feat  = frac_diff_ffd(np.log(bars["close"]), d=d_star)

vol    = ewma_volatility(bars["close"], span=100)
events = cusum_filter(bars["close"], threshold=vol)
t1     = add_vertical_barrier(events, bars["close"], pd.Timedelta(days=5))
ev     = get_events(bars["close"], events, pt_sl=(1, 1), trgt=vol, t1=t1)
labels = get_bins(ev, bars["close"])                       # bin ∈ {-1, 0, +1}
```

## Non-negotiable leakage rules

1. **d\*** is fit on training data only, then frozen.
2. Volatility estimates are strictly point-in-time (GARCH refits on
   expanding windows; forecasts only, never fitted values read backward).
3. Bars are stamped with their **close** time; labels with their
   **barrier-touch** time. The `(t0, t1)` interval of every label feeds
   Module 5's purging/embargo directly.
4. Events whose vertical barrier falls past end-of-data are **dropped**,
   not clamped.

## Disclaimer

Research software. Nothing here is investment advice; live deployment
requires execution, risk, and compliance layers outside this repo's scope.
