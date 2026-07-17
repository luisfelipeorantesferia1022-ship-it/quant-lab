"""
Synthetic tick-data generator — a stand-in for Databento/Polygon feeds.

Purpose
-------
Exercise the ENTIRE pipeline (bars -> fracdiff -> vol -> CUSUM -> triple
barrier -> CPCV -> DSR) without paid data. The generator reproduces the
stylized facts our estimators are built to handle:

    * volatility clustering ......... per-tick GARCH(1,1) variance process
    * fat tails / news shocks ....... rare jump returns that feed BACK into
                                      the GARCH recursion (so a jump raises
                                      subsequent vol, as in real markets)
    * activity clustering ........... tick arrival intensity proportional to
                                      instantaneous variance (busy tape when
                                      vol is high) => irregular timestamps
    * trading sessions .............. ticks fold into consecutive 6.5h
                                      business-day sessions (no weekend tape)
    * volume dynamics ............... lognormal sizes scaled by vol regime,
                                      with a U-shaped intraday profile
                                      (heavy open/close, quiet lunch)
    * microstructure noise .......... bid-ask bounce with persistent
                                      aggressor side, prices on a 1-cent grid

IMPORTANT — no alpha by construction
------------------------------------
Log-price innovations are serially independent (given the vol path): the
series is a martingale. Any "edge" a model appears to find on this data
is spurious BY CONSTRUCTION. That makes it the perfect fixture for
Module 5: a correct CPCV + DSR implementation must conclude "no skill"
here. If it ever reports significance, we have a leak.

Output matches the `data.bars` input contract exactly:
DataFrame[price, size] on a tz-aware, sorted DatetimeIndex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_ticks(
    n_ticks: int = 100_000,
    s0: float = 100.0,
    start: str = "2024-01-02",
    base_vol: float = 1.2e-4,      # long-run per-tick return vol (~1.2 bps)
    garch_alpha: float = 0.08,     # ARCH (shock) coefficient
    garch_beta: float = 0.90,      # GARCH (persistence) coefficient
    jump_prob: float = 5e-4,       # per-tick probability of a news jump
    jump_scale: float = 8.0,       # jump stdev, in units of base_vol
    mean_interarrival_s: float = 4.0,
    session_seconds: int = 23_400,  # 6.5h regular trading session
    spread_bps: float = 1.0,        # quoted spread in basis points
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate a tick tape. See module docstring for the model.

    Returns
    -------
    DataFrame[price, size], tz-aware UTC DatetimeIndex, strictly sorted.
    """
    if garch_alpha + garch_beta >= 1.0:
        raise ValueError("GARCH requires alpha + beta < 1 (covariance stationarity).")
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # 1. Returns: GARCH(1,1) with jump feedback
    #    sigma2_t = omega + alpha * r_{t-1}^2 + beta * sigma2_{t-1}
    #    r_t      = sigma_t * z_t + J_t
    #    Jumps enter r, so the ARCH term propagates them into future vol —
    #    volatility clusters *around* news, exactly like real tape.
    # ------------------------------------------------------------------ #
    v_long = base_vol**2
    omega = v_long * (1.0 - garch_alpha - garch_beta)

    z = rng.standard_normal(n_ticks)
    jumps = (rng.random(n_ticks) < jump_prob) * rng.normal(
        0.0, jump_scale * base_vol, n_ticks
    )

    sigma2 = np.empty(n_ticks)
    r = np.empty(n_ticks)
    s2 = v_long  # start at the long-run level
    # Path-dependent recursion: an honest loop (cheap: ~0.1s for 100k ticks).
    for t in range(n_ticks):
        sigma2[t] = s2
        r[t] = np.sqrt(s2) * z[t] + jumps[t]
        s2 = omega + garch_alpha * r[t] * r[t] + garch_beta * s2

    mid = s0 * np.exp(np.cumsum(r))  # efficient (unobserved) mid price

    # ------------------------------------------------------------------ #
    # 2. Arrival times: exponential inter-arrivals whose rate scales with
    #    the variance regime, then folded into consecutive 6.5h sessions.
    # ------------------------------------------------------------------ #
    activity = np.clip(sigma2 / v_long, 0.25, 25.0)  # busy tape when vol is high
    dt = rng.exponential(mean_interarrival_s / activity)
    cum = np.cumsum(dt)

    day_idx = (cum // session_seconds).astype(np.int64)
    sec_in_day = cum % session_seconds

    session_opens = (
        pd.bdate_range(start=start, periods=int(day_idx.max()) + 1, tz="UTC")
        + pd.Timedelta(hours=14, minutes=30)  # 09:30 New York in UTC (approx.)
    )
    ts = session_opens[day_idx] + pd.to_timedelta(sec_in_day, unit="s")

    # ------------------------------------------------------------------ #
    # 3. Volume: lognormal base, scaled by vol regime (news => size spikes)
    #    and a U-shaped intraday profile (heavy open/close).
    # ------------------------------------------------------------------ #
    x = sec_in_day / session_seconds  # position within the session, [0, 1)
    u_shape = 1.0 + 1.5 * (2.0 * x - 1.0) ** 2
    size = np.maximum(
        1.0, np.round(rng.lognormal(4.0, 1.0, n_ticks) * activity**0.75 * u_shape)
    )

    # ------------------------------------------------------------------ #
    # 4. Observed trade price: mid +/- half-spread with a persistent
    #    aggressor side (order flow is autocorrelated), on a 1-cent grid.
    # ------------------------------------------------------------------ #
    flips = rng.random(n_ticks) < 0.30  # P(side change) — 0.70 persistence
    side = rng.choice([-1.0, 1.0]) * np.cumprod(np.where(flips, -1.0, 1.0))
    price = np.round(mid * (1.0 + side * spread_bps * 1e-4 / 2.0), 2)

    out = pd.DataFrame({"price": price, "size": size}, index=pd.DatetimeIndex(ts, name="ts"))
    assert out.index.is_monotonic_increasing
    return out
