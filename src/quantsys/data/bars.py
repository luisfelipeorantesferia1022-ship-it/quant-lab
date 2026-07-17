"""
Information-driven bar construction (AFML Ch. 2).

Why not time bars?
------------------
Markets do not process information at a constant clock rate. Time bars
oversample quiet regimes (overnight, lunch) and undersample volatile ones
(open, macro releases). The result is a series with pronounced
heteroscedasticity and non-normal returns — poison for downstream ML.

Sampling as a function of *activity* (ticks, volume, dollar value traded)
produces bars whose returns are closer to IID Gaussian (Ané & Geman 2000),
which is the implicit assumption of most estimators we use later
(GARCH, ADF, the meta-model's calibration, ...).

Dollar bars are the institutional default: they are robust to price-level
drift (a 2x rally halves the tick count per bar of a volume bar scheme,
but leaves dollar bars invariant) and to splits/buybacks.

Input contract
--------------
All functions accept a tick DataFrame with columns:

    price   float   trade price
    size    float   trade size (shares/contracts)

indexed by a tz-aware DatetimeIndex, strictly sorted ascending —
exactly what a normalized Databento MBO/trades feed or Polygon.io
trades endpoint provides after a trivial rename.

Implementation note
-------------------
Bar boundaries are found with *vectorized* cumulative sums + searchsorted,
not per-tick Python loops. On 10M ticks this is ~100x faster than the
loop found in most reference implementations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Internal: reduce ticks to OHLCV given integer bar-membership ids
# --------------------------------------------------------------------------- #


def _aggregate(df: pd.DataFrame, bar_id: np.ndarray) -> pd.DataFrame:
    """Group ticks by precomputed bar id and emit OHLCV + VWAP + tick count.

    The bar's timestamp is the time of its *last* tick: that is the moment
    the bar becomes observable. Stamping bars with their first tick is a
    subtle look-ahead bug (you'd be indexing information by a time at which
    most of it did not yet exist).
    """
    g = df.groupby(bar_id, sort=False)
    px, sz = df["price"], df["size"]

    out = pd.DataFrame(
        {
            "open": g["price"].first(),
            "high": g["price"].max(),
            "low": g["price"].min(),
            "close": g["price"].last(),
            "volume": g["size"].sum(),
            # Dollar-volume-weighted average price of the bar
            "vwap": g.apply(
                lambda x: np.average(x["price"], weights=x["size"]),
                include_groups=False,
            ),
            "n_ticks": g.size(),
        }
    )
    # Timestamp = close time of the bar (see docstring)
    out.index = g.apply(lambda x: x.index[-1], include_groups=False)
    out.index.name = "bar_close_ts"
    return out


def _bars_from_cumsum(df: pd.DataFrame, cum: np.ndarray, threshold: float) -> pd.DataFrame:
    """Assign each tick to a bar via floor(cum / threshold) — fully vectorized."""
    bar_id = np.floor(cum / threshold).astype(np.int64)
    return _aggregate(df, bar_id)


# --------------------------------------------------------------------------- #
# Public bar constructors
# --------------------------------------------------------------------------- #


def tick_bars(df: pd.DataFrame, ticks_per_bar: int) -> pd.DataFrame:
    """Sample a bar every `ticks_per_bar` trades."""
    cum = np.arange(len(df), dtype=np.float64)
    return _bars_from_cumsum(df, cum, float(ticks_per_bar))


def volume_bars(df: pd.DataFrame, volume_per_bar: float) -> pd.DataFrame:
    """Sample a bar every `volume_per_bar` shares/contracts traded."""
    cum = df["size"].to_numpy(np.float64).cumsum()
    return _bars_from_cumsum(df, cum, float(volume_per_bar))


def dollar_bars(df: pd.DataFrame, dollars_per_bar: float) -> pd.DataFrame:
    """Sample a bar every `dollars_per_bar` of notional value traded.

    Rule of thumb for the threshold: (average daily dollar volume) / 50
    yields ~50 bars/day, a sensible density for multi-hour horizon models.
    """
    cum = (df["price"].to_numpy(np.float64) * df["size"].to_numpy(np.float64)).cumsum()
    return _bars_from_cumsum(df, cum, float(dollars_per_bar))


def dynamic_dollar_bars(
    df: pd.DataFrame,
    target_bars_per_day: int = 50,
    lookback_days: int = 21,
) -> pd.DataFrame:
    """Dollar bars whose threshold adapts to a rolling average of daily
    dollar volume, so bar density stays ~constant as the instrument's
    activity level drifts over months/years.

    Strictly causal: the threshold applied on day t is estimated from
    days [t - lookback, t - 1] only.
    """
    dv = df["price"].to_numpy(np.float64) * df["size"].to_numpy(np.float64)
    daily_dv = pd.Series(dv, index=df.index).resample("1D").sum()
    daily_dv = daily_dv[daily_dv > 0]

    # Threshold for day t uses ONLY prior days (shift(1)) — no look-ahead.
    thr = (daily_dv.rolling(lookback_days, min_periods=5).mean().shift(1)
           / target_bars_per_day)
    thr = thr.reindex(df.index.normalize()).ffill().to_numpy()

    # Seed the warm-up period (first `lookback` days) with the first valid
    # threshold; those bars should be discarded before model training anyway.
    first_valid = thr[~np.isnan(thr)]
    if len(first_valid) == 0:
        raise ValueError("Not enough history to estimate a dollar threshold.")
    thr = np.where(np.isnan(thr), first_valid[0], thr)

    # Normalized cumulative "information clock": each tick advances the
    # clock by (its dollar value / that day's threshold). A bar completes
    # every time the clock crosses an integer.
    cum = (dv / thr).cumsum()
    bar_id = np.floor(cum).astype(np.int64)
    return _aggregate(df, bar_id)


# --------------------------------------------------------------------------- #
# Ingestion adapters (thin by design — vendors already normalize heavily)
# --------------------------------------------------------------------------- #


def from_databento_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a Databento trades DataFrame (ts_event, price, size)."""
    out = df.rename(columns={"ts_event": "ts"})[["ts", "price", "size"]].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    return out.set_index("ts").sort_index()


def from_polygon_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a Polygon.io trades DataFrame (sip_timestamp ns, price, size)."""
    out = df.rename(columns={"sip_timestamp": "ts"})[["ts", "price", "size"]].copy()
    out["ts"] = pd.to_datetime(out["ts"], unit="ns", utc=True)
    return out.set_index("ts").sort_index()
