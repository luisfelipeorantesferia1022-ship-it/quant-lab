"""
Event sampling — the symmetric CUSUM filter (AFML snippet 2.4).

Why sample events at all?
-------------------------
Labeling every bar produces massively overlapping, serially dependent
labels (bar t and bar t+1 share almost their entire forward window) and
wastes model capacity on stretches where nothing happened. Instead we
label only *events*: moments where cumulative log-price movement since
the last event exceeds a threshold. The CUSUM filter is the standard
change-point detector for this: it fires when evidence of a shift
accumulates, and — unlike a Bollinger-style trigger — it cannot fire
repeatedly from noise hovering around a level, because it resets to zero
after each event.

The threshold is set relative to point-in-time volatility so event
density stays roughly constant across vol regimes.

This is one of the few genuinely path-dependent computations in the
stack (each step's state depends on the previous step's reset), so it is
a Python loop over a numpy array rather than a vectorized expression.
At one pass over pre-extracted float64 arrays it handles millions of
bars in seconds; wrap with numba if it ever becomes the bottleneck.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cusum_filter(close: pd.Series, threshold: pd.Series | float) -> pd.DatetimeIndex:
    """Symmetric CUSUM filter on log-prices.

    Parameters
    ----------
    close     : bar close prices.
    threshold : trigger level for cumulative log-returns. Pass a Series
                (e.g. some multiple of `ewma_volatility`) to make the filter
                vol-adaptive; a float gives the fixed-threshold variant.

    Returns
    -------
    DatetimeIndex of event timestamps (a subset of `close.index`), to be
    fed to `triple_barrier.get_events` as `t_events`.
    """
    log_px = np.log(close.to_numpy(np.float64))
    diff = np.diff(log_px)

    if isinstance(threshold, pd.Series):
        # Align threshold to the return timestamps; ffill gaps conservatively.
        h = threshold.reindex(close.index).ffill().to_numpy(np.float64)[1:]
    else:
        h = np.full(len(diff), float(threshold))

    events = []
    s_pos, s_neg = 0.0, 0.0
    for i in range(len(diff)):
        if np.isnan(diff[i]) or np.isnan(h[i]):
            continue
        # Accumulate drift evidence; floors at zero enforce one-sidedness.
        s_pos = max(0.0, s_pos + diff[i])
        s_neg = min(0.0, s_neg + diff[i])
        if s_pos > h[i]:
            events.append(i + 1)  # +1: diff[i] is the return INTO bar i+1
            s_pos = 0.0
        elif s_neg < -h[i]:
            events.append(i + 1)
            s_neg = 0.0

    return pd.DatetimeIndex(close.index[events])
