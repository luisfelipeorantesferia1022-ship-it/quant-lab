"""
Helpers that turn a daily price panel into an `Events` table.

Every hypothesis script repeats the same three steps: label each event with a
triple barrier, measure the basket over the same window, and price the round
trip. Doing them here keeps the definitions identical across hypotheses, so a
difference in results is a difference in the idea, not in the plumbing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantsys.labeling import add_vertical_barrier, get_bins, get_events


def label_events(close: pd.Series, t_events: pd.DatetimeIndex, trgt: pd.Series,
                 pt_sl: tuple[float, float], max_hold: pd.Timedelta,
                 side: pd.Series | None = None, min_ret: float = 1e-4,
                 series_ended: bool = False) -> pd.DataFrame:
    """Triple-barrier outcome per event, expressed as the LONG return.

    Returns DataFrame[ret, t1, trgt, touch] indexed by t0. With symmetric
    barriers the touch time does not depend on side, so `ret` is simply the
    long return. With asymmetric barriers the barrier search is run with the
    rule's side and the result is converted back to the long return, so every
    downstream formula can apply `position * ret` uniformly.
    """
    close = close.dropna()
    t_events = pd.DatetimeIndex(t_events).intersection(close.index)
    if len(t_events) == 0:
        return pd.DataFrame(columns=["ret", "t1", "trgt", "touch"])
    t1v = add_vertical_barrier(t_events, close, max_hold)
    if series_ended:
        # The stock stopped trading before the end of the data (a delisting),
        # so an expiry past its last bar is a real exit at the last close,
        # not an unknowable outcome (amendment B3).
        t1v = t1v.fillna(close.index[-1])
        t1v[t1v <= t1v.index] = pd.NaT          # entered on the last bar: no trade
    use_side = side if (side is not None and pt_sl[0] != pt_sl[1]) else None
    ev = get_events(close, t_events, pt_sl=pt_sl, trgt=trgt, min_ret=min_ret,
                    t1=t1v, side=use_side)
    if ev.empty:
        return pd.DataFrame(columns=["ret", "t1", "trgt", "touch"])
    bins = get_bins(ev, close)
    ret = bins["ret"]
    if use_side is not None:
        ret = ret * ev["side"].reindex(ret.index)        # back to long return
    return pd.DataFrame({"ret": ret, "t1": bins["t1"], "trgt": bins["trgt"],
                         "touch": ev["touch"].reindex(ret.index)})


def basket_returns(close_panel: pd.DataFrame, t0: pd.DatetimeIndex, t1: pd.DatetimeIndex,
                   member_mask: pd.DataFrame | None = None) -> np.ndarray:
    """Equal-weight return of the universe over each event's own [t0, t1].

    A name counts if it has a price at t0 (and is a member at t0 when a mask
    is given). A name that stops trading inside the window is carried at its
    last price: delisting returns are not dropped, because dropping them would
    remove the worst outcomes from the benchmark (the bias the crypto
    project's evaluate.forward_returns refuses by default).
    """
    px = close_panel.sort_index()
    filled = px.ffill()
    idx = px.index
    i0 = idx.searchsorted(pd.DatetimeIndex(t0), side="right") - 1
    i1 = idx.searchsorted(pd.DatetimeIndex(t1), side="right") - 1
    raw = px.to_numpy()
    fil = filled.to_numpy()
    out = np.full(len(i0), np.nan)
    mask_arr = member_mask.reindex(index=idx, columns=px.columns).fillna(False).to_numpy() \
        if member_mask is not None else None
    for k, (a, b) in enumerate(zip(i0, i1)):
        if a < 0 or b < a:
            continue
        p0 = raw[a]
        ok = np.isfinite(p0) & (p0 > 0)
        if mask_arr is not None:
            ok &= mask_arr[a]
        if not ok.any():
            continue
        out[k] = float(np.nanmean(fil[b, ok] / p0[ok] - 1.0))
    return out
