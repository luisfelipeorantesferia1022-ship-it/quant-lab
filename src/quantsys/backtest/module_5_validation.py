"""
Module 5 — Combinatorial Purged Cross-Validation and deflated performance
metrics (AFML Ch. 7 & 12; Bailey & López de Prado 2012, 2014).

Why standard k-fold is broken for financial labels
--------------------------------------------------
A triple-barrier label formed at t0 is a function of the price path over
[t0, t1] — it is information ABOUT AN INTERVAL, not a point. If a training
sample's interval overlaps a test sample's interval, the model has been
shown part of the test answer: leakage. Random k-fold shuffling maximizes
exactly this overlap. Two surgical fixes:

    PURGING   Remove from the training set every sample whose label
              interval [t0_i, t1_i] overlaps the test set's interval span.

    EMBARGO   Even after purging, features at t just after the test block
              (serially correlated with test-period features) leak test
              information backward into training. Drop an additional
              window of h samples immediately FOLLOWING each test block.

Why combinatorial (CPCV) rather than one walk-forward pass
----------------------------------------------------------
A single backtest path yields a single Sharpe ratio — a point estimate
with enormous variance that the researcher then implicitly maximizes by
iterating on the strategy. CPCV splits the sample into N groups and
forms every C(N, k) combination of k test groups. Reassembling the
out-of-sample group predictions yields

    n_paths = C(N, k) * k / N

complete backtest paths, i.e. a DISTRIBUTION of Sharpe ratios. Note that
k = 1 recovers plain purged K-fold as a special case.

The multiple-testing bill: PSR and DSR
--------------------------------------
The Sharpe ratio estimator is itself a random variable with standard
error inflated by skewed, fat-tailed returns (Mertens 2002):

    se(SR) = sqrt( (1 - g3*SR + (g4 - 1)/4 * SR^2) / (T - 1) )

with g3 = skewness, g4 = raw kurtosis (3 for a Gaussian).

    PSR(SR*) = Phi( (SR_hat - SR*) / se(SR_hat) )
             = P[ true SR > SR* | observed data ]

DSR replaces the benchmark SR* with the Sharpe you'd expect the BEST of
N unskilled trials to show, given the variance across trial SRs
(expected maximum of N iid Gaussians, Bailey & López de Prado 2014):

    SR0 = sqrt(V[SR_n]) * ( (1-gamma) * Z^-1(1 - 1/N)
                          +  gamma    * Z^-1(1 - 1/(N*e)) )
    DSR = PSR(SR0)

where gamma is the Euler-Mascheroni constant. In words: "after paying
the selection-bias bill for having tried N configurations, what is the
probability this strategy has any skill at all?"

All Sharpe ratios here are per-observation (NON-annualized): PSR/DSR
compare SR to its sampling error, and both must be in the same units.
"""

from __future__ import annotations

import itertools
from math import comb, e as _E

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329

# ========================================================================== #
# Combinatorial Purged Cross-Validation
# ========================================================================== #


class CombinatorialPurgedCV:
    """CPCV splitter operating on triple-barrier label intervals.

    Parameters
    ----------
    n_groups      : N — number of contiguous, chronological groups.
    n_test_groups : k — groups held out for testing per split.
                    k=1 degenerates to plain purged K-fold.
    embargo_pct   : fraction of the sample dropped from training
                    immediately after each test block (serial-correlation
                    guard). 0.01-0.02 is typical.

    The splitter consumes `t1`: a pd.Series of label END times indexed by
    label START times (exactly the [t0, t1] columns emitted by
    labeling.get_events / get_bins). It never sees X or y — leakage
    control is purely a property of the label geometry.
    """

    def __init__(self, n_groups: int = 6, n_test_groups: int = 2,
                 embargo_pct: float = 0.01):
        if not 0 < n_test_groups < n_groups:
            raise ValueError("Require 0 < n_test_groups < n_groups.")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = float(embargo_pct)

    # ------------------------------------------------------------------ #
    # Combinatorics
    # ------------------------------------------------------------------ #

    def get_n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        # Each group is tested in C(N-1, k-1) splits; stitching one test
        # occurrence of every group per path yields C(N,k)*k/N full paths.
        return self.get_n_splits() * self.n_test_groups // self.n_groups

    def get_groups(self, n_samples: int) -> list[np.ndarray]:
        """Contiguous chronological partition of [0, n) into N groups."""
        return np.array_split(np.arange(n_samples), self.n_groups)

    def path_assignments(self) -> pd.DataFrame:
        """Map every (split, test_group) pair to a backtest path id.

        Deterministic stitching rule: the j-th time (in split order) a
        group appears as a test group, its predictions belong to path j.
        Every path then contains each group exactly once => each path is
        one complete out-of-sample pass over the whole sample.
        """
        rows, seen = [], {g: 0 for g in range(self.n_groups)}
        combos = itertools.combinations(range(self.n_groups), self.n_test_groups)
        for split_id, combo in enumerate(combos):
            for g in combo:
                rows.append({"split": split_id, "group": g, "path": seen[g]})
                seen[g] += 1
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Splitting with purge + embargo
    # ------------------------------------------------------------------ #

    def split(self, t1: pd.Series):
        """Yield (train_idx, test_idx, test_groups) positional index arrays.

        t1 : label end times indexed by label start times, chronologically
             sorted, no NaT (drop unresolved events upstream).
        """
        if t1.isna().any():
            raise ValueError("t1 contains NaT — drop unresolved events first.")
        if not t1.index.is_monotonic_increasing:
            raise ValueError("t1 must be sorted by event start time.")

        n = len(t1)
        # int64 ns since epoch: tz-safe, cheap comparisons.
        t0i = pd.DatetimeIndex(t1.index).asi8
        t1i = pd.DatetimeIndex(t1).asi8
        groups = self.get_groups(n)
        h = int(np.ceil(n * self.embargo_pct))  # embargo width in samples

        for combo in itertools.combinations(range(self.n_groups), self.n_test_groups):
            test_mask = np.zeros(n, dtype=bool)
            for g in combo:
                test_mask[groups[g]] = True
            train_mask = ~test_mask

            for g in combo:
                g_start = t0i[groups[g][0]]          # first label start in group
                g_end = t1i[groups[g]].max()         # last label END in group

                # PURGE: drop any train sample whose label interval
                # [t0_i, t1_i] intersects the test group's span
                # [g_start, g_end]. Standard interval-overlap test.
                overlaps = (t0i <= g_end) & (t1i >= g_start)
                train_mask &= ~overlaps

                # EMBARGO: additionally drop the h samples whose t0 falls
                # right after the test group's last label expiry. (numpy
                # slicing is safely clipped at the array end.)
                emb_start = np.searchsorted(t0i, g_end, side="right")
                train_mask[emb_start: emb_start + h] = False

            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask), combo


# ========================================================================== #
# Sharpe-ratio inference: PSR / DSR
# ========================================================================== #


def sharpe_ratio(returns: np.ndarray | pd.Series) -> float:
    """Plain per-observation Sharpe (mean/std, ddof=1). NOT annualized —
    see module docstring for why PSR/DSR must use per-observation units."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def _moments(returns: np.ndarray) -> tuple[float, float, int]:
    """(skewness g3, RAW kurtosis g4, T). Gaussian => g3=0, g4=3."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[~np.isnan(r)]
    t = len(r)
    c = r - r.mean()
    sd = c.std(ddof=0)
    if sd == 0 or t < 4:
        return 0.0, 3.0, t
    g3 = float((c**3).mean() / sd**3)
    g4 = float((c**4).mean() / sd**4)
    return g3, g4, t


def probabilistic_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    sr_benchmark: float = 0.0,
) -> float:
    """PSR = P[true SR > sr_benchmark], adjusting the SR standard error
    for sample length, skewness and kurtosis (Bailey & LdP 2012).

    A PSR below ~0.95 means the observed Sharpe is statistically
    indistinguishable from the benchmark at the 5% level.
    """
    sr = sharpe_ratio(returns)
    g3, g4, t = _moments(np.asarray(returns))
    if t < 2:
        return np.nan
    # Mertens (2002) variance of the SR estimator under non-normality.
    var_sr = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2) / (t - 1)
    if var_sr <= 0:  # numerically degenerate (extreme moments)
        return np.nan
    return float(norm.cdf((sr - sr_benchmark) / np.sqrt(var_sr)))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """E[max SR] of `n_trials` unskilled (true SR = 0) strategies whose
    estimated SRs have cross-sectional variance `var_trial_sr`.

    This is the false-discovery hurdle: run enough backtests and the best
    one WILL look good. Grows like sqrt(2 * ln N) — slowly, but never stops.
    """
    if n_trials < 2 or var_trial_sr <= 0:
        return 0.0
    return float(
        np.sqrt(var_trial_sr)
        * (
            (1.0 - EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n_trials)
            + EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n_trials * _E))
        )
    )


def deflated_sharpe_ratio(
    selected_returns: np.ndarray | pd.Series,
    trial_sharpes: np.ndarray | list[float],
) -> tuple[float, float]:
    """DSR of the SELECTED (best) strategy given all trials that were run.

    Parameters
    ----------
    selected_returns : return series of the strategy you chose to report
                       (typically the best-looking one — that's the point).
    trial_sharpes    : per-observation SRs of ALL configurations tried,
                       including the selected one. Under-counting trials
                       under-deflates: log every run you make.

    Returns
    -------
    (dsr, sr0) : DSR = PSR evaluated at the multiple-testing hurdle SR0.
                 DSR < 0.95 => the "discovery" is not significant at 5%
                 once selection bias is paid for.
    """
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    sr0 = expected_max_sharpe(len(trials), trials.var(ddof=1))
    return probabilistic_sharpe_ratio(selected_returns, sr_benchmark=sr0), sr0
