"""
Point-in-time volatility estimators used to scale barrier widths.

The triple-barrier method needs, at each event time t, an estimate of the
volatility the position will experience over its holding horizon. Two
estimators are provided:

* `ewma_volatility` — RiskMetrics-style EWMA of squared returns. Cheap,
  robust, always available. This is the AFML default (getDailyVol).

* `garch_volatility` — GARCH(1,1) one-step-ahead *forecasts*, refit on an
  expanding window. GARCH captures volatility clustering explicitly
  (persistence α+β) and mean-reverts to the long-run level, so barriers
  widen entering turbulence and tighten as it decays, faster than EWMA.

CRITICAL — point-in-time discipline: the value stamped at time t must be
computable from information available strictly BEFORE t acts on it. Both
estimators here are causal; the GARCH variant refits on expanding windows
and only ever stores *forecasts* made from past data. Never fit a single
GARCH on the full sample and read fitted conditional vols back in time —
that is in-sample leakage dressed up as sophistication.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ewma_volatility(
    close: pd.Series,
    span: int = 100,
    horizon: pd.Timedelta = pd.Timedelta(days=1),
) -> pd.Series:
    """EWMA volatility of `horizon`-spaced returns (AFML snippet 3.1).

    Returns are computed against the price one `horizon` in the past
    (via searchsorted on the irregular bar index — bars are NOT evenly
    spaced in time, so `pct_change(k)` would be wrong).

    The result is the estimated standard deviation of a one-`horizon`
    return, i.e. directly in the units the barrier widths need.
    """
    idx = close.index
    # For each bar t, locate the most recent bar at or before t - horizon.
    prior_pos = idx.searchsorted(idx - horizon) - 1
    valid = prior_pos >= 0

    ret = pd.Series(np.nan, index=idx)
    ret[valid] = close.to_numpy()[valid.nonzero()[0]] / close.to_numpy()[prior_pos[valid]] - 1.0

    # EWMA std of those returns. min_periods guards the unstable warm-up.
    return ret.ewm(span=span, min_periods=max(10, span // 10)).std()


def garch_volatility(
    close: pd.Series,
    refit_every: int = 50,
    min_train: int = 500,
    dist: str = "t",
) -> pd.Series:
    """One-step-ahead GARCH(1,1) volatility forecasts, expanding-window refit.

    r_t = μ + ε_t,   ε_t = σ_t z_t,   σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}

    Parameters
    ----------
    refit_every : bars between parameter refits. Between refits, forecasts
                  still roll forward bar-by-bar using the last fitted
                  parameters (cheap filter update, no refit needed).
    min_train   : minimum bars before the first fit; earlier values are NaN.
    dist        : innovation distribution; Student-t ("t") accommodates the
                  fat tails that Gaussian GARCH underestimates.

    Returns
    -------
    pd.Series of forecast per-bar return volatility (same units as returns),
    stamped at the bar the forecast is FOR, computed only from bars before it.

    Requires the `arch` package. Falls back with a clear error if missing.
    """
    try:
        from arch import arch_model
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "garch_volatility requires the 'arch' package: pip install arch. "
            "Use ewma_volatility as a dependency-free alternative."
        ) from e

    ret = close.pct_change().dropna()
    # arch is numerically happiest with returns scaled to ~percent units.
    scale = 100.0
    r = ret.to_numpy() * scale

    sigma = np.full(len(ret), np.nan)
    fitted = None

    for t in range(min_train, len(ret)):
        if fitted is None or (t - min_train) % refit_every == 0:
            # Full MLE refit on r[0:t] — strictly past data w.r.t. the target.
            am = arch_model(r[:t], vol="GARCH", p=1, q=1, dist=dist, rescale=False)
            fitted = am.fit(disp="off", show_warning=False)
        else:
            # Between refits: re-filter the (now longer) history through the
            # LAST fitted parameters. `fix` runs the GARCH recursion without
            # re-optimizing, so new returns update σ² but parameters stay
            # frozen — a pure filter update, still fully causal.
            am = arch_model(r[:t], vol="GARCH", p=1, q=1, dist=dist, rescale=False)
            fitted = am.fix(fitted.params, first_obs=0)
        # One-step-ahead forecast of σ_t using information through t-1.
        f = fitted.forecast(horizon=1, reindex=False)
        sigma[t] = np.sqrt(f.variance.to_numpy()[-1, 0]) / scale

    out = pd.Series(sigma, index=ret.index, name="garch_vol")
    return out.reindex(close.index)
