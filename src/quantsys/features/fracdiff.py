"""
Fractional differentiation with a fixed-width window (FFD) — AFML Ch. 5.

The stationarity vs. memory dilemma
-----------------------------------
Raw prices are non-stationary (an ML model trained on them learns the
price *level*, which never recurs out-of-sample). The standard fix —
integer differencing, i.e. returns — is a d=1 operator that annihilates
essentially all of the series' memory: returns of liquid instruments have
autocorrelations statistically indistinguishable from zero, so the model
is asked to predict from near-white-noise.

Integer differencing is a false dichotomy. The differencing operator
(1 - B)^d, with B the backshift operator, is well defined for *real*
d via the binomial series:

    (1 - B)^d = Σ_{k=0}^{∞} (-1)^k C(d, k) B^k

which yields lag weights obeying the cheap recursion

    w_0 = 1
    w_k = -w_{k-1} * (d - k + 1) / k

For 0 < d < 1 the weights decay slowly (hyperbolically), so the
transformed series retains long memory — high correlation with the
original level series — while (for d above some threshold d*) passing
an ADF test for stationarity. The research task is to find the *minimum*
d that achieves stationarity: minimum differencing = maximum memory.

Why the fixed-width window (FFD) variant
----------------------------------------
The "expanding window" implementation uses every past observation, so
early observations are computed from short windows and carry a drifting
negative bias — the transform is not even weakly stationary in its own
weights. FFD truncates the weight sequence where |w_k| falls below a
tolerance, giving every output point an identical weight vector. Same
filter everywhere => no window-length artifacts, and the transform is a
proper time-invariant causal FIR filter (which is also what makes the
vectorized implementation below possible).

Practical guidance
------------------
* Apply to log-prices, not raw prices (multiplicative -> additive).
* Typical equity/futures log-price series achieve ADF stationarity at
  d* ≈ 0.3-0.6 while retaining correlation > 0.95 with the original.
* Fit d* on the training set only and freeze it — re-estimating d on
  data that includes the test period is a leakage channel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #


def get_ffd_weights(d: float, threshold: float = 1e-5, max_width: int = 10_000) -> np.ndarray:
    """Binomial-series weights of (1-B)^d, truncated where |w_k| < threshold.

    Parameters
    ----------
    d         : real differencing order (0 = identity, 1 = plain returns).
    threshold : truncation tolerance. Smaller => longer window => more
                memory retained but more warm-up data consumed.
    max_width : hard cap so pathological (tiny-d) calls can't allocate
                unbounded windows.

    Returns
    -------
    np.ndarray of shape (W,), ordered w_0 (current obs) ... w_{W-1} (oldest).
    """
    w = [1.0]
    k = 1
    while k < max_width:
        w_k = -w[-1] * (d - k + 1) / k  # binomial recursion (see module docstring)
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
    return np.asarray(w, dtype=np.float64)


# --------------------------------------------------------------------------- #
# FFD transform (vectorized)
# --------------------------------------------------------------------------- #


def frac_diff_ffd(
    series: pd.Series | pd.DataFrame,
    d: float,
    threshold: float = 1e-5,
) -> pd.Series | pd.DataFrame:
    """Fixed-width-window fractional differentiation.

    output[t] = Σ_{k=0}^{W-1} w_k · x[t-k]

    Implemented as one matrix-vector product over a strided view of the
    input — zero Python-level loops over time. On a 1M-point series this
    runs in milliseconds versus minutes for the naive per-t loop.

    The first (W-1) observations cannot be computed with a full window
    and are returned as NaN — they must be *dropped*, never imputed.

    NaN policy: input NaNs are forward-filled for the internal
    convolution, but any output whose window touched an original NaN is
    masked back to NaN. This keeps the operator causal and honest.
    """
    if isinstance(series, pd.DataFrame):
        # Column-wise application keeps per-column NaN masks independent.
        return pd.DataFrame(
            {c: frac_diff_ffd(series[c], d, threshold) for c in series.columns},
            index=series.index,
        )

    w = get_ffd_weights(d, threshold)
    width = len(w)
    x = series.to_numpy(np.float64)
    n = len(x)

    out = np.full(n, np.nan)
    if n < width:
        return pd.Series(out, index=series.index, name=series.name)

    nan_mask = np.isnan(x)
    if nan_mask.any():
        x = pd.Series(x).ffill().to_numpy()

    # windows[i] = [x[i], ..., x[i+width-1]]  (oldest -> newest within row)
    windows = np.lib.stride_tricks.sliding_window_view(x, width)
    # w is ordered current-first, so reverse it to align with the window rows.
    out[width - 1:] = windows @ w[::-1]

    # Invalidate any output computed over a window containing an input NaN.
    if nan_mask.any():
        bad = np.lib.stride_tricks.sliding_window_view(nan_mask, width).any(axis=1)
        out[width - 1:][bad] = np.nan

    return pd.Series(out, index=series.index, name=series.name)


# --------------------------------------------------------------------------- #
# Optimal (minimum) d search
# --------------------------------------------------------------------------- #


def find_min_ffd_order(
    series: pd.Series,
    d_grid: np.ndarray | None = None,
    threshold: float = 1e-5,
    p_value_cutoff: float = 0.05,
    adf_regression: str = "c",
) -> tuple[float | None, pd.DataFrame]:
    """Scan differencing orders and return the smallest d whose FFD series
    passes the ADF test — the point of maximum retained memory subject to
    stationarity (AFML Fig. 5.5, "d* search").

    Parameters
    ----------
    series          : log-price series (training window ONLY — see module
                      docstring on leakage).
    d_grid          : candidate orders; default 0.0 .. 1.0 step 0.05.
    p_value_cutoff  : ADF significance level for declaring stationarity.
    adf_regression  : deterministic terms in the ADF regression
                      ("c" = constant; use "ct" if a trend is plausible).

    Returns
    -------
    (d_star, diagnostics)
        d_star      : minimal passing order, or None if none passed.
        diagnostics : DataFrame indexed by d with columns
                      [adf_stat, p_value, corr_with_original, n_obs],
                      ready to plot as the classic memory-vs-stationarity
                      trade-off chart.
    """
    from statsmodels.tsa.stattools import adfuller  # local import: heavy dep

    if d_grid is None:
        d_grid = np.round(np.arange(0.0, 1.0001, 0.05), 4)

    rows = {}
    for d in d_grid:
        fd = frac_diff_ffd(series, float(d), threshold).dropna()
        if len(fd) < 50:  # too little data for a meaningful ADF test
            continue
        stat, p_val, *_ = adfuller(fd, maxlag=1, regression=adf_regression, autolag=None)
        rows[float(d)] = {
            "adf_stat": stat,
            "p_value": p_val,
            # Pearson corr with the ORIGINAL series over the overlap —
            # this is the "memory retained" axis of the trade-off.
            "corr_with_original": float(np.corrcoef(series.loc[fd.index], fd)[0, 1]),
            "n_obs": len(fd),
        }

    diagnostics = pd.DataFrame.from_dict(rows, orient="index").rename_axis("d")
    passed = diagnostics[diagnostics["p_value"] <= p_value_cutoff]
    d_star = float(passed.index.min()) if len(passed) else None
    return d_star, diagnostics
