"""
Triple-Barrier labeling (AFML Ch. 3) with meta-labeling support.

The method
----------
For each sampled event t0, project three barriers over the forward path:

    upper  : profit-take  at  close[t0] * (1 + pt_mult * σ_t0 * side)
    lower  : stop-loss    at  close[t0] * (1 - sl_mult * σ_t0 * side)
    vertical: time expiry at  t0 + max_holding

The label is decided by which barrier the path touches FIRST:

    +1  upper touched first     (profit-take hit)
    -1  lower touched first     (stop-loss hit)
     0 / sign(ret)  vertical touched first (position expired)

Barrier widths scale with point-in-time volatility σ_t0 (from
`labeling.volatility`), so a "1σ profit-take" means the same thing in
calm 2017 as in violent 2020. Fixed-percent barriers silently change
their meaning across regimes — a classic source of unstable labels.

Why this beats fixed-horizon labeling
-------------------------------------
sign(ret over next N bars) ignores the path: a trade that was down 8%
before recovering to +1% is labeled identically to one that went
straight up. Real positions have stop-losses; the triple-barrier method
labels what a real position would have experienced.

Meta-labeling (Module 3 hook)
-----------------------------
When `side` is provided (the PRIMARY model's directional forecast, ±1),
barriers become asymmetric around that side's P&L and `get_bins` returns
labels in {0, 1}: "did the primary signal make money?". A secondary
model trained on these binary labels learns to predict the primary
model's precision — its probability output is the conviction score that
drives Kelly position sizing in Module 3.

Implementation notes
--------------------
* `get_events`/`_apply_barriers` iterate over events, not bars, with the
  forward path sliced per event via searchsorted. Event counts (CUSUM-
  filtered) are typically 1-2 orders of magnitude smaller than bar
  counts, and each event's work is pure vectorized numpy.
* Every output timestamp is the time a barrier was TOUCHED — the label
  is observable only from that moment. Module 5's purging logic consumes
  exactly this (t0, t1) interval structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Vertical barrier
# --------------------------------------------------------------------------- #


def add_vertical_barrier(
    t_events: pd.DatetimeIndex,
    close: pd.Series,
    max_holding: pd.Timedelta = pd.Timedelta(days=5),
) -> pd.Series:
    """For each event, the timestamp of the first bar at/after t0 + max_holding.

    Events whose expiry falls beyond the end of data get NaT: they must be
    dropped (their outcome is unknowable), never clamped to the last bar —
    clamping would leak the fact that the dataset ends (a real-time system
    doesn't know that).
    """
    idx = close.index
    pos = idx.searchsorted(t_events + max_holding)
    t1 = pd.Series(pd.NaT, index=t_events, dtype=idx.dtype)
    in_range = pos < len(idx)
    t1[in_range] = idx[pos[in_range]]
    return t1


# --------------------------------------------------------------------------- #
# Horizontal barriers — first-touch search
# --------------------------------------------------------------------------- #


def _apply_barriers(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: tuple[float, float],
) -> pd.DataFrame:
    """First-touch times of the profit-take and stop-loss barriers.

    `events` must carry columns [t1, trgt, side]. Returns a copy with
    columns [pt, sl] holding the touch timestamps (NaT if never touched
    before t1). AFML snippet 3.2, restructured for clarity.
    """
    out = events.copy()
    px = close.to_numpy(np.float64)
    idx = close.index

    pt_mult, sl_mult = pt_sl
    # dtype=idx.dtype preserves the index's timezone exactly.
    pt_times = pd.Series(pd.NaT, index=events.index, dtype=idx.dtype)
    sl_times = pd.Series(pd.NaT, index=events.index, dtype=idx.dtype)

    # Precompute integer positions of every event's start and end once.
    start_pos = idx.searchsorted(events.index)
    end_pos = idx.searchsorted(events["t1"].fillna(idx[-1]))

    for i, (t0, row) in enumerate(events.iterrows()):
        s, e = start_pos[i], end_pos[i] + 1  # inclusive of the t1 bar
        path = px[s:e]
        if len(path) < 2:
            continue
        # Path return FROM THE EVENT PRICE, signed by the bet side so that
        # "up" always means "the position is making money".
        ret = (path / path[0] - 1.0) * row["side"]

        # Barrier levels in signed-return space. A multiplier of 0 disables
        # that barrier (used when labeling for meta-labeling asymmetrically).
        pt_level = pt_mult * row["trgt"] if pt_mult > 0 else np.inf
        sl_level = -sl_mult * row["trgt"] if sl_mult > 0 else -np.inf

        pt_hits = np.flatnonzero(ret >= pt_level)
        sl_hits = np.flatnonzero(ret <= sl_level)
        if pt_hits.size:
            pt_times.iloc[i] = idx[s + pt_hits[0]]
        if sl_hits.size:
            sl_times.iloc[i] = idx[s + sl_hits[0]]

    out["pt"] = pt_times
    out["sl"] = sl_times
    return out


# --------------------------------------------------------------------------- #
# Event assembly
# --------------------------------------------------------------------------- #


def get_events(
    close: pd.Series,
    t_events: pd.DatetimeIndex,
    pt_sl: tuple[float, float],
    trgt: pd.Series,
    min_ret: float = 0.0,
    t1: pd.Series | None = None,
    side: pd.Series | None = None,
) -> pd.DataFrame:
    """Assemble the events table and resolve each event's first barrier touch.

    Parameters
    ----------
    close    : bar close prices.
    t_events : event start times (typically from `cusum_filter`).
    pt_sl    : (profit_take_mult, stop_loss_mult) in units of trgt.
               (1, 1) is symmetric; (0, 2) disables the profit-take, etc.
    trgt     : point-in-time volatility (unit width of a barrier), indexed
               like `close` or at least covering `t_events`.
    min_ret  : drop events whose target width is below this — barriers
               tighter than costs+spread produce noise labels.
    t1       : vertical barriers from `add_vertical_barrier`. If None,
               events only expire at end-of-data (discouraged: unbounded
               holding periods).
    side     : primary-model direction (+1/-1) for meta-labeling. If None,
               side=1 with symmetric barriers => directional labels.

    Returns
    -------
    DataFrame indexed by t0 with columns:
        t1    : time of FIRST touch among {pt, sl, vertical}
        trgt  : target width used
        side  : bet side used
        touch : which barrier was touched first ('pt' | 'sl' | 'vertical')
    """
    trgt = trgt.reindex(t_events)
    trgt = trgt[trgt > min_ret].dropna()

    if t1 is None:
        # No vertical barrier: expire at end-of-data. These labels are
        # right-censored — acceptable for research, not for production.
        t1 = pd.Series(close.index[-1], index=trgt.index)
    else:
        t1 = t1.reindex(trgt.index)
        # Unknown expiry => unknowable label => drop (see add_vertical_barrier).
        known = t1.notna()
        trgt, t1 = trgt[known], t1[known]

    if side is None:
        side_ = pd.Series(1.0, index=trgt.index)
    else:
        side_ = side.reindex(trgt.index).dropna()
        trgt, t1 = trgt.loc[side_.index], t1.loc[side_.index]

    events = pd.DataFrame({"t1": t1, "trgt": trgt, "side": side_})
    if events.empty:
        events["touch"] = pd.Series(dtype=object)
        return events

    touched = _apply_barriers(close, events, pt_sl)

    # First touch = row-wise min over the three barrier times (NaT ignored).
    barrier_times = touched[["pt", "sl", "t1"]]
    events["t1"] = barrier_times.min(axis=1)
    events["touch"] = barrier_times.idxmin(axis=1).map(
        {"pt": "pt", "sl": "sl", "t1": "vertical"}
    )
    return events


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #


def get_bins(events: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Convert resolved events into training labels (AFML snippet 3.5/3.7).

    Directional mode (no meta-labeling — `get_events` ran with side=None):
        bin ∈ {-1, 0, +1}:  sign of the realized return; 0 iff the vertical
        barrier expired the trade (optional — many practitioners keep
        sign(ret) even on expiry; we keep 0 to teach the model "no-trade").

    Meta-labeling mode (side was provided):
        bin ∈ {0, 1}:  1 iff the primary model's bet closed profitable.
        The secondary model is a *precision* predictor, not a direction one.

    Returns DataFrame indexed by t0 with columns [ret, trgt, bin, t1].
    `ret` is the realized signed return over [t0, t1] — Module 3 reuses it
    for Kelly payoff-ratio estimates and Module 5 for backtest P&L.
    """
    ev = events.dropna(subset=["t1"])
    px0 = close.reindex(ev.index).to_numpy(np.float64)
    px1 = close.reindex(ev["t1"]).to_numpy(np.float64)

    out = pd.DataFrame(index=ev.index)
    out["ret"] = (px1 / px0 - 1.0) * ev["side"].to_numpy()
    out["trgt"] = ev["trgt"]
    out["t1"] = ev["t1"]

    meta_mode = not (ev["side"] == 1.0).all()

    if meta_mode:
        # Meta-label: did the primary signal pay off?
        out["bin"] = (out["ret"] > 0).astype(int)
        # A stop-loss touch is a failed signal even if the path later
        # recovered — the position would have been closed at the stop.
        out.loc[ev["touch"] == "sl", "bin"] = 0
    else:
        out["bin"] = np.sign(out["ret"]).astype(int)
        out.loc[ev["touch"] == "vertical", "bin"] = 0

    return out
