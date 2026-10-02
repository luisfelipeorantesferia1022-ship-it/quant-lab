"""
Label uniqueness and sample weighting (AFML Ch. 4).

The problem this solves
-----------------------
A triple-barrier label is not a point observation. It is a claim about an
INTERVAL [t0, t1]. When two labels' intervals overlap, they are partly
reporting the same price path — they are not two independent observations,
they are closer to one observation counted twice.

Standard ML treats every row of the training matrix as equally informative and
equally independent. On overlapping financial labels both assumptions are
false, with two distinct consequences:

    TRAINING    Redundant labels are effectively duplicated samples. The model
                over-weights whatever regime happened to generate the densest
                cluster of overlapping labels, and bagged estimators lose most
                of their variance reduction because bootstrap draws are no
                longer close to independent.

    INFERENCE   PSR and DSR divide by sqrt(T-1). Feeding them the raw label
                count when labels overlap 80x understates the standard error
                by ~9x, which turns economically trivial Sharpe ratios into
                apparent certainties. This is not a subtle bias. It is the
                difference between "no evidence" and "p < 0.001".

The measure
-----------
For each bar t, let c_t be the number of labels whose interval spans t —
the CONCURRENCY. A label that lives alone at t contributes a full unit of
independent information there; a label sharing t with nine others contributes
a tenth. So define the uniqueness of label i at time t as 1/c_t, and the
label's AVERAGE UNIQUENESS as the mean of 1/c_t over its own lifespan:

    u_i = (1 / (t1_i - t0_i + 1)) * sum_{t in [t0_i, t1_i]} 1 / c_t

u_i lies in (0, 1]. It is 1 when the label never overlaps anything, and 1/k
when it is perfectly stacked with k-1 others.

Summing u over all labels gives the EFFECTIVE SAMPLE SIZE: the number of
non-overlapping observations your overlapping labels are actually worth.
That is the T you should hand to PSR and DSR.

Sample weights
--------------
Two ingredients, following AFML 4.10:

    uniqueness      down-weight redundant labels
    return attribution   up-weight labels that carry more information, i.e.
                    those spanning larger absolute price movement, since a
                    label formed over a flat stretch tells you less

Optionally a time decay, so older observations matter less in a
non-stationary market without being discarded outright.

Implementation note
-------------------
AFML's reference implementation loops over labels and slices a Series per
label, which is O(n * span) and unusable past a few thousand labels. Here
concurrency is computed with two searchsorted calls and uniqueness with a
prefix sum, so the whole thing is O(n log n) and runs on millions of labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "num_concurrent_events",
    "average_uniqueness",
    "effective_sample_size",
    "time_decay_weights",
    "sample_weights",
]


# --------------------------------------------------------------------------- #
# Concurrency
# --------------------------------------------------------------------------- #


def num_concurrent_events(t1: pd.Series, bar_index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Number of labels live at each bar.

    Parameters
    ----------
    t1        : label end times indexed by label start times (the (t0, t1)
                geometry emitted by labeling.get_events / get_bins).
    bar_index : bars over which to evaluate concurrency. Defaults to the label
                start times themselves, which is the right choice when you only
                care about uniqueness AT event times (our case) and avoids
                requiring the full bar series.

    Returns
    -------
    pd.Series of counts indexed by `bar_index`.

    A label counts as live on the CLOSED interval [t0, t1]: it is open at the
    bar that spawned it and at the bar whose price closed it.
    """
    if t1.isna().any():
        raise ValueError("t1 contains NaT — drop unresolved events first.")

    t0v = pd.DatetimeIndex(t1.index).asi8
    t1v = pd.DatetimeIndex(t1).asi8
    if (t1v < t0v).any():
        raise ValueError("t1 must be >= t0 for every label.")

    idx = pd.DatetimeIndex(bar_index) if bar_index is not None else pd.DatetimeIndex(t1.index)
    bars = idx.asi8

    # started[i] = labels with t0 <= bar_i ; ended[i] = labels with t1 < bar_i
    starts = np.sort(t0v)
    ends = np.sort(t1v)
    started = np.searchsorted(starts, bars, side="right")
    ended = np.searchsorted(ends, bars, side="left")
    return pd.Series(started - ended, index=idx, name="concurrency")


# --------------------------------------------------------------------------- #
# Uniqueness
# --------------------------------------------------------------------------- #


def average_uniqueness(t1: pd.Series, bar_index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Average uniqueness u_i in (0, 1] for every label.

    u_i = mean over the label's lifespan of 1 / concurrency.

    Computed with a prefix sum over 1/concurrency, so each label costs two
    array lookups rather than a slice.
    """
    idx = pd.DatetimeIndex(bar_index) if bar_index is not None else pd.DatetimeIndex(t1.index)
    idx = idx.sort_values()

    conc = num_concurrent_events(t1, idx).to_numpy(np.float64)
    # A bar with zero concurrency contributes nothing and must not divide by 0.
    inv = np.divide(1.0, conc, out=np.zeros_like(conc), where=conc > 0)

    prefix = np.concatenate([[0.0], np.cumsum(inv)])
    bars = idx.asi8

    t0v = pd.DatetimeIndex(t1.index).asi8
    t1v = pd.DatetimeIndex(t1).asi8

    # Half-open positions of the closed interval [t0, t1] within `bars`.
    lo = np.searchsorted(bars, t0v, side="left")
    hi = np.searchsorted(bars, t1v, side="right")
    span = np.maximum(hi - lo, 1)          # guard degenerate/out-of-range spans

    u = (prefix[hi] - prefix[lo]) / span
    # Numerical safety: uniqueness is a mean of values in (0, 1].
    u = np.clip(u, 0.0, 1.0)
    return pd.Series(u, index=t1.index, name="uniqueness")


def effective_sample_size(t1: pd.Series, bar_index: pd.DatetimeIndex | None = None) -> float:
    """Number of NON-OVERLAPPING observations the label set is worth.

    This is the principled replacement for the raw label count when computing
    PSR / DSR. Sum of average uniqueness, per AFML Ch. 4.

    Sanity anchors:
        * n perfectly disjoint labels          -> ESS = n
        * k labels stacked on identical spans  -> ESS = 1
    """
    return float(average_uniqueness(t1, bar_index).sum())


# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #


def time_decay_weights(u: pd.Series, last_weight: float = 0.5) -> pd.Series:
    """Linear decay in CUMULATIVE UNIQUENESS, not in calendar time (AFML 4.11).

    Decaying on the clock is wrong when observations are unevenly spaced: a
    quiet year would shed as much weight as a busy one. Decaying in cumulative
    uniqueness spends the decay budget on information actually received.

    last_weight : weight of the OLDEST observation.
                    1.0  -> no decay
                    0.0  -> oldest observation gets zero weight
                    <0   -> the oldest -last_weight share is erased entirely
    """
    cum = u.sort_index().cumsum()
    total = cum.iloc[-1]
    if total <= 0:
        return pd.Series(1.0, index=u.index, name="time_decay")

    if last_weight >= 0:
        slope = (1.0 - last_weight) / total
    else:
        slope = 1.0 / ((last_weight + 1) * total)
    const = 1.0 - slope * total

    w = const + slope * cum
    w[w < 0] = 0.0
    return w.reindex(u.index).rename("time_decay")


def sample_weights(
    t1: pd.Series,
    ret: pd.Series | None = None,
    bar_index: pd.DatetimeIndex | None = None,
    last_weight: float = 1.0,
    normalize: bool = True,
) -> pd.Series:
    """Per-label training weights: uniqueness x |return| x optional time decay.

    Parameters
    ----------
    t1          : label end times indexed by start times.
    ret         : realized return per label. If given, labels spanning larger
                  absolute moves are weighted up — they carry more signal than
                  labels formed over flat stretches. If None, weights are
                  uniqueness alone.
    last_weight : passed to time_decay_weights. 1.0 disables decay.
    normalize   : scale so the weights average 1.0, which keeps regularisation
                  strengths and learning rates comparable to the unweighted fit.

    Returns
    -------
    pd.Series of non-negative weights aligned to t1.index, ready to hand to
    any sklearn/xgboost `sample_weight` argument.
    """
    u = average_uniqueness(t1, bar_index)
    w = u.copy()

    if ret is not None:
        r = ret.reindex(u.index).astype(float).abs()
        # Attribute the move across the label's concurrency, then take the
        # magnitude: labels that were alone during a big move score highest.
        w = w * r.fillna(0.0)
        if not np.isfinite(w).any() or w.sum() <= 0:
            w = u.copy()                      # degenerate returns -> uniqueness only

    if last_weight != 1.0:
        w = w * time_decay_weights(u, last_weight)

    w = w.clip(lower=0.0)
    if normalize and w.sum() > 0:
        w = w * (len(w) / w.sum())
    return w.rename("sample_weight")
