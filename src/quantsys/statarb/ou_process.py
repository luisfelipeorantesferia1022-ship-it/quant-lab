"""
Ornstein-Uhlenbeck spread model — exact-discretization MLE (Module 4).

The model
---------
    dX_t = theta * (mu - X_t) dt + sigma dW_t

theta : mean-reversion speed. The tradeable quantity is its transform
        half_life = ln(2) / theta — how long a deviation takes to decay
        halfway back. Entry/exit z-score lookbacks, holding periods and
        the triple-barrier vertical barrier for spread trades should all
        be set in units of the half-life, not arbitrary calendar windows.
mu    : long-run spread level (where the spread is "supposed" to be).
sigma : instantaneous vol. The stationary distribution is
        N(mu, sigma^2 / (2 theta)) — its std is the natural unit for
        z-scoring the spread.

Why exact MLE and not "regress dX on X"
---------------------------------------
The naive Euler regression dX = a + b*X + e is biased for coarse dt
(it linearizes the exponential decay). The OU process observed at
interval dt is EXACTLY an AR(1):

    X_{t+dt} = X_t e^{-theta dt} + mu (1 - e^{-theta dt}) + eps,
    eps ~ N(0, sigma^2 (1 - e^{-2 theta dt}) / (2 theta))

so the Gaussian likelihood has a CLOSED-FORM maximizer in the sufficient
statistics (sums below) — no numerical optimizer, fully vectorized, and
unbiased in dt. (Finite-sample estimation of theta still needs several
half-lives of data: with T << half_life there is simply no information
about reversion in the sample.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OUParams:
    theta: float           # mean-reversion speed (per unit of dt)
    mu: float              # long-run mean
    sigma: float           # instantaneous volatility
    half_life: float       # ln(2)/theta, in units of dt
    stationary_std: float  # sigma / sqrt(2 theta) — z-score denominator
    dt: float
    n_obs: int


def fit_ou_mle(x: pd.Series | np.ndarray, dt: float = 1.0) -> OUParams:
    """Closed-form Gaussian MLE of (theta, mu, sigma) from a regularly
    sampled path. Raises ValueError when the path shows no mean
    reversion (the implied AR(1) coefficient >= 1) — callers treat that
    as "not tradeable", not as a number.
    """
    v = np.asarray(x, dtype=np.float64)
    v = v[~np.isnan(v)]
    n = len(v) - 1
    if n < 20:
        raise ValueError("Too few observations to fit an OU process.")

    # Sufficient statistics of consecutive pairs (x_prev, x_next).
    xp, xn = v[:-1], v[1:]
    sx, sy = xp.sum(), xn.sum()
    sxx, sxy, syy = (xp @ xp), (xp @ xn), (xn @ xn)

    # MLE of the long-run mean.
    denom = n * (sxx - sxy) - (sx**2 - sx * sy)
    if abs(denom) < 1e-300:
        raise ValueError("Degenerate path (constant?).")
    mu = (sy * sxx - sx * sxy) / denom

    # MLE of the AR(1) decay a = exp(-theta dt).
    num = sxy - mu * (sx + sy) + n * mu**2
    den = sxx - 2 * mu * sx + n * mu**2
    if den <= 0 or num <= 0:
        raise ValueError("No mean reversion detectable (invalid decay).")
    a = num / den
    if a >= 1.0:
        raise ValueError("AR(1) coefficient >= 1: path is not mean-reverting.")
    theta = -np.log(a) / dt

    # MLE of the innovation variance, then de-discretized to sigma.
    resid_var = (
        syy - 2 * a * sxy + a**2 * sxx
        - 2 * mu * (1 - a) * (sy - a * sx)
        + n * (mu * (1 - a)) ** 2
    ) / n
    resid_var = max(resid_var, 0.0)
    sigma = np.sqrt(resid_var * 2 * theta / (1 - a**2))

    return OUParams(
        theta=float(theta),
        mu=float(mu),
        sigma=float(sigma),
        half_life=float(np.log(2) / theta),
        stationary_std=float(sigma / np.sqrt(2 * theta)),
        dt=dt,
        n_obs=n + 1,
    )


def ou_zscore(x: pd.Series | np.ndarray, params: OUParams):
    """Deviation from the long-run mean in stationary-distribution units.
    |z| ~ 2 is the classic entry zone; z ~ 0 the exit. Thresholds should
    be validated through Module 5, not eyeballed."""
    return (x - params.mu) / params.stationary_std


def simulate_ou(
    theta: float, mu: float, sigma: float,
    x0: float, n: int, dt: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Exact-discretization OU simulator (test fixture; error-free for any dt)."""
    rng = np.random.default_rng(seed)
    a = np.exp(-theta * dt)
    innov_sd = sigma * np.sqrt((1 - a**2) / (2 * theta))
    out = np.empty(n)
    out[0] = x0
    eps = rng.standard_normal(n - 1) * innov_sd
    for t in range(1, n):  # AR(1) recursion — inherently sequential
        out[t] = a * out[t - 1] + mu * (1 - a) + eps[t - 1]
    return out
