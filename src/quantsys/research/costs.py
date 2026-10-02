"""
Trading costs, estimated per ticker and per day.

Until now every P&L in this repo was `position * return`: free to trade, at
any size, at the close. The crypto project closed four strategies whose real
edge was a fraction of what acting on it costs, and the only way to see that is
to charge costs and to run the same fills at zero cost beside them. Zero cost
tells you whether there is a SIGNAL; real cost tells you whether it PAYS.

THE COST OF ONE ROUND TRIP, PER UNIT OF POSITION
------------------------------------------------
    2 x (half_spread + commission + regulatory + slippage)      stock leg
  + 2 x hedge_leg                                                hedge leg

* half_spread is not in any fee schedule and is usually the largest term. It
  is ESTIMATED from the daily High/Low with Corwin-Schultz (2012), the same
  estimator the crypto project validated against injected spreads. Trailing
  window, lagged one day, so the cost charged on day t uses only bars before t.
* The hedge leg is the basket (or SPY) short that turns a long into a market-
  neutral bet. It is charged because the gate scores hedged P&L.
* Market impact is NOT modelled. At retail size in S&P 500 names it is small;
  state it as a limit rather than pretend otherwise.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quantsys.research.config import load_config


def corwin_schultz_series(high: pd.Series, low: pd.Series) -> pd.Series:
    """Per-day Corwin-Schultz spread estimate (fraction, not percent).

    Each value uses bars t-1 and t. Negative estimates are set to 0, the
    standard treatment, which biases the spread DOWN (conservative in the
    sense of not inventing costs, optimistic for the strategy).
    """
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    out = np.full(len(h), np.nan)
    if len(h) < 2:
        return pd.Series(out, index=high.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(h / l) ** 2
        beta = hl[:-1] + hl[1:]
        gamma = np.log(np.maximum(h[:-1], h[1:]) / np.minimum(l[:-1], l[1:])) ** 2
        k = 3.0 - 2.0 * math.sqrt(2.0)
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s = np.where(np.isfinite(s), np.maximum(s, 0.0), np.nan)
    out[1:] = s
    return pd.Series(out, index=high.index, name="cs_spread")


def half_spread_bps(ohlcv: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    """Point-in-time half-spread in bps: trailing mean, shifted one day,
    floored and capped. A cap matters because the estimator reads a quiet,
    wide-ranging day as pure spread."""
    c = (cfg or load_config())["costs"]
    s = corwin_schultz_series(ohlcv["High"], ohlcv["Low"])
    trailing = s.rolling(c["half_spread_window"], min_periods=5).mean().shift(1)
    hs = trailing * 1e4 / 2.0
    return hs.clip(lower=c["half_spread_floor_bps"], upper=c["half_spread_cap_bps"])


def round_trip_cost(ohlcv: pd.DataFrame, at: pd.DatetimeIndex, hedged: bool = True,
                    cfg: dict | None = None) -> pd.Series:
    """Round-trip cost (fraction of notional) for a position opened at each
    timestamp in `at`. Uses the half-spread known at entry."""
    c = (cfg or load_config())["costs"]
    hs = half_spread_bps(ohlcv, cfg).reindex(at, method="ffill")
    hs = hs.fillna(c["half_spread_cap_bps"])        # unknown spread => assume the worst
    per_side = hs + c["commission_bps"] + c["regulatory_bps"] + c["slippage_bps"]
    rt = 2.0 * per_side
    if hedged:
        rt = rt + 2.0 * c["hedge_leg_bps"]
    return (rt / 1e4).rename("cost_rt")


def fixed_round_trip(bps_per_side: float, hedged: bool = True, cfg: dict | None = None) -> float:
    """Flat cost for instruments with no OHLC (a synthetic spread) or for tests."""
    c = (cfg or load_config())["costs"]
    rt = 2.0 * bps_per_side + (2.0 * c["hedge_leg_bps"] if hedged else 0.0)
    return rt / 1e4
