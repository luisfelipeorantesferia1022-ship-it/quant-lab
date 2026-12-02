# quantsys — Capacity-Constrained Quantitative Trading Engine

An institutional-grade research and trading laboratory built on Marcos
López de Prado's *Advances in Financial Machine Learning*. No latency
arms race: the edge is rigorous feature engineering, leak-proof
validation, and meta-labeled position sizing on multi-hour/multi-day
horizons.

**Status: all five modules implemented and verified end-to-end** on
synthetic (alpha-free, GARCH-driven) tick data — see the test verdicts
below.

## Directory structure

```
quant/
├── pyproject.toml              # numpy, pandas, statsmodels, arch, sklearn, xgboost, scipy
├── config/                     # instrument specs, barrier params, API keys (never committed)
├── data/
│   ├── raw/                    # vendor tick/MBO dumps (Databento / Polygon.io)
│   └── processed/              # bars, features, labels (parquet)
├── notebooks/                  # research only — nothing in here ships
├── src/quantsys/
│   ├── data/                   # MODULE 1a ✅
│   │   ├── bars.py             #   tick/volume/dollar/dynamic-dollar bars (vectorized)
│   │   └── synthetic.py        #   GARCH+jumps tick generator (martingale: leakage canary)
│   ├── features/               # MODULE 1b ✅
│   │   └── fracdiff.py         #   FFD fractional differentiation + minimal-d* search
│   ├── labeling/               # MODULE 2 ✅
│   │   ├── volatility.py       #   point-in-time EWMA + expanding-refit GARCH(1,1)
│   │   ├── filters.py          #   symmetric CUSUM event filter (vol-adaptive)
│   │   └── triple_barrier.py   #   triple-barrier labels, directional + meta modes
│   ├── models/                 # MODULE 2b ✅
│   │   └── alpha_engine.py     #   XGBoost primary + calibrated RF meta-model;
│   │                           #   inner purged K-fold for honest meta-labels
│   ├── sizing/                 # MODULE 3 ✅ (single-asset; portfolio layer pending)
│   │   └── kelly.py            #   fractional Kelly with conviction veto and cap
│   ├── statarb/                # MODULE 4 ✅
│   │   ├── johansen.py         #   VECM rank test + pair scanner (w/ spread half-life)
│   │   ├── ou_process.py       #   closed-form exact-discretization OU MLE
│   │   └── kalman_beta.py      #   recursive [beta, alpha] filter, innovation z-score
│   └── backtest/               # MODULE 5 ✅
│       └── module_5_validation.py  # CPCV (purge+embargo), PSR / DSR
└── tests/
    └── test_smoke.py           # end-to-end integration suite (all passing)
```

## Pipeline flow

```
ticks ─▶ dollar bars ─▶ FFD features ─┐
              │                       ├─▶ PRIMARY model (direction ±1)
              ├─▶ EWMA/GARCH vol ─┐   │            │
              └─▶ CUSUM events ───┴─▶ triple barrier ─▶ meta-labels {0,1}
                                                              │
                                        META model ─▶ P(signal correct)
                                                              │
                                     fractional Kelly (veto/cap) ─▶ position

statarb branch:  universe ─▶ Johansen scan (admission) ─▶ Kalman β (live hedge)
                 ─▶ innovation z + OU half-life ─▶ spread = synthetic instrument
                 ─▶ enters the SAME barrier/meta/Kelly pipeline above

everything ─▶ CPCV (purged + embargoed, C(N,k) splits, k·C(N,k)/N paths)
          ─▶ per-path Sharpe distribution ─▶ PSR ─▶ DSR (selection-bias bill)
```

## Quick start

```powershell
py -m pip install -e .
py tests\test_smoke.py        # full end-to-end verification
```

```python
# Alpha engine (Modules 1, 2, 2b, 3) — see tests/test_smoke.py for full wiring
engine = AlphaEngine(random_state=0).fit(X_train, ret_train, t1_train)
out = engine.predict(X_test)          # side, p_meta, Kelly size, position

# Statarb (Module 4)
scan = scan_cointegrated_pairs(log_prices)          # Johansen admission
kf   = KalmanHedgeRatio(delta=1e-4, r=1e-4)
sig  = kf.filter(log_x, log_y)                      # live beta + innovation z
ou   = fit_ou_mle(sig["innovation"])                # half-life for horizons
```

## Verified properties (what the test suite proves)

1. **No leakage**: every CPCV split is brute-force checked — zero
   train/test label-interval overlaps, zero embargo violations.
2. **Honest meta-labeling**: the meta-model only ever sees the primary's
   out-of-sample behavior (inner purged K-fold inside every training fold).
3. **The canary sings**: on martingale data the full dual-model engine
   yields DSR = 0.000 — the harness cannot be fooled into certifying
   skill that is not there (naive PSR of the best path reads 0.85!).
4. **Statarb estimators recover ground truth**: OU MLE within tolerance
   of known parameters, Johansen admits the true pair (hedge 0.670 vs
   true 0.667) and rejects impostors, Kalman tracks a drifting beta with
   corr ≈ 1.00 and no lookback window.

## Non-negotiable leakage rules

1. **d\*** is fit on training data only, then frozen.
2. Volatility estimates are strictly point-in-time (GARCH refits on
   expanding windows; forecasts only, never fitted values read backward).
3. Bars are stamped with their **close** time; labels with their
   **barrier-touch** time; the `(t0, t1)` interval of every label feeds
   purging/embargo directly.
4. Events whose vertical barrier falls past end-of-data are **dropped**,
   not clamped.
5. Every backtest reports **DSR with the true trial count**, not the
   Sharpe of the best path.

## Roadmap (post-trial, with real data)

* Swap `generate_ticks` → `from_databento_trades` / `from_polygon_trades`
  (drop-in: contracts already match).
* Portfolio layer: convex risk parity / Black-Litterman across sleeves.
* Sample-weighting by label uniqueness (AFML Ch. 4) in both models.
* Execution/risk/compliance layers live OUTSIDE this repo by design.

## Disclaimer

Research software. Nothing here is investment advice; live deployment
requires execution, risk, and compliance layers outside this repo's scope.
