"""
Recursive Kalman filter for the dynamic hedge ratio (Module 4).

The problem with rolling-window regressions
-------------------------------------------
A 60-bar rolling OLS beta (a) lags the true relationship by ~half the
window, (b) jumps when an old outlier FALLS OUT of the window — a change
in your hedge today caused by data from three months ago, and (c) forces
a discrete, arbitrary memory length. The Kalman filter replaces the
window with a probabilistic state that updates a little on every
observation: exponential, not truncated, memory — and strictly causal
by construction (the estimate at t uses observations up to t only).

State-space model
-----------------
    state:        s_t = [beta_t, alpha_t]'          (hedge ratio, offset)
    transition:   s_t = s_{t-1} + w_t,   w ~ N(0, Q)    (random walk)
    observation:  y_t = beta_t * x_t + alpha_t + v_t,  v ~ N(0, R)

with y = log price of the dependent leg, x = log price of the hedge leg.

Q is parameterized by `delta` via Q = delta / (1 - delta) * I — the
standard scaling (Montana et al. 2009): larger delta => faster
adaptation, noisier beta; smaller => smoother, slower. Calibrate delta
so beta moves on the timescale you believe the RELATIONSHIP moves
(weeks/months), not the spread (days).

The innovation IS the trading signal
------------------------------------
e_t = y_t - E[y_t | info_{t-1}] is the spread surprise under the
current hedge, and sqrt(S_t) its model-implied std — so e_t / sqrt(S_t)
is a self-normalizing z-score with no lookback window at all. Feed the
OU half-life (ou_process.py) of the innovation series into holding-
period decisions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class KalmanHedgeRatio:
    """Recursive [beta, alpha] estimator for one pair.

    Parameters
    ----------
    delta : state-noise scale (see module docstring). 1e-5..1e-3 typical.
    r     : observation-noise variance, in (log-price)^2 units. Set to
            roughly the square of the spread's per-bar noise; too small
            makes beta chase the spread it is supposed to measure.
    p0    : initial state variance — large (diffuse prior) so the first
            observations dominate the warm-up.
    """

    def __init__(self, delta: float = 1e-4, r: float = 1e-4, p0: float = 1.0):
        self.q = delta / (1.0 - delta)
        self.r = float(r)
        self.state = np.zeros(2)                   # [beta, alpha]
        self.P = np.eye(2) * float(p0)             # state covariance

    def step(self, x: float, y: float) -> tuple[float, float, float, float]:
        """One predict/update cycle. Returns (beta, alpha, e, sqrt(S)):
        the POST-update state and the PRE-update innovation (the honest
        out-of-sample surprise — that is the tradeable number)."""
        # --- predict: random-walk state, covariance inflates by Q ------
        self.P[0, 0] += self.q
        self.P[1, 1] += self.q

        # --- innovation ------------------------------------------------
        h = np.array([x, 1.0])                     # observation vector
        y_hat = h @ self.state                     # E[y | info before this obs]
        e = y - y_hat
        Ph = self.P @ h
        s = h @ Ph + self.r                        # innovation variance (scalar)

        # --- update ----------------------------------------------------
        k = Ph / s                                 # Kalman gain (2,)
        self.state = self.state + k * e
        self.P = self.P - np.outer(k, Ph)          # (I - k h') P

        return float(self.state[0]), float(self.state[1]), float(e), float(np.sqrt(s))

    def filter(self, x: pd.Series, y: pd.Series) -> pd.DataFrame:
        """Run the filter over two aligned (log-)price series.

        Returns DataFrame[beta, alpha, innovation, innov_std, z]:
            z = innovation / innov_std — the self-normalizing spread
            z-score. The first ~dozens of rows are warm-up (diffuse
            prior): gate signals on a burn-in before trading them.
        """
        df = pd.concat({"x": x, "y": y}, axis=1).dropna()
        xv, yv = df["x"].to_numpy(np.float64), df["y"].to_numpy(np.float64)
        n = len(df)
        out = np.empty((n, 4))
        for i in range(n):                         # sequential by nature
            out[i] = self.step(xv[i], yv[i])
        res = pd.DataFrame(
            out, index=df.index, columns=["beta", "alpha", "innovation", "innov_std"]
        )
        res["z"] = res["innovation"] / res["innov_std"]
        return res
