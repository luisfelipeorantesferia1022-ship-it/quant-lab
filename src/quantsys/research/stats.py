"""
Inference that does not count one observation many times.

Two independent corrections, because they fix different problems:

  clustered_t      positions opened in the same week share the market's move.
                   Treating them as independent inflates t by roughly
                   sqrt(positions per week). Ported from the crypto project's
                   factor_engine, where it is what killed the 2024 result.

  psr_at           PSR with an explicit sample size, so it can be evaluated at
                   the EFFECTIVE sample size (sum of label uniqueness) instead
                   of the raw label count. bridge_audit.py showed the raw count
                   turning DSR 0.0 into DSR 1.0 on the same returns.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantsys.backtest import expected_max_sharpe, sharpe_ratio
from quantsys.labeling.uniqueness import average_uniqueness


def clustered_t(values, clusters) -> tuple[float, float, int]:
    """(mean, t, n_clusters) with standard errors clustered on `clusters`."""
    x = np.asarray(values, dtype="float64")
    cl = np.asarray(clusters)
    ok = np.isfinite(x)
    x, cl = x[ok], cl[ok]
    n = len(x)
    if n < 2:
        return float("nan"), float("nan"), 0
    m = float(x.mean())
    g = pd.DataFrame({"e": x - m, "g": cl}).groupby("g")["e"].sum()
    k = len(g)
    if k < 2:
        return m, float("nan"), k
    # small-sample correction k/(k-1), the usual CR1 adjustment
    var = float((g ** 2).sum()) / (n ** 2) * k / (k - 1)
    se = math.sqrt(var) if var > 0 else float("nan")
    return m, (m / se if se and se == se else float("nan")), k


def week_clusters(t0: pd.DatetimeIndex) -> np.ndarray:
    """Calendar-week id of each event start: the default clustering unit."""
    idx = pd.DatetimeIndex(t0)
    iso = idx.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def effective_sample_size(t1: pd.Series) -> float:
    """Sum of average uniqueness over the label set. Labels from different
    tickers that are open at the same time count as overlapping, which is the
    conservative choice: same-day positions in correlated names are not
    independent evidence."""
    s = t1.sort_index()
    if len(s) == 0:
        return 0.0
    return float(average_uniqueness(s).sum())


def psr_at(returns, sr_benchmark: float, t: float) -> float:
    """P[true SR > sr_benchmark] with sample size `t` (Mertens SE)."""
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) < 4 or t < 2:
        return float("nan")
    sr = sharpe_ratio(r)
    c = r - r.mean()
    sd = c.std(ddof=0)
    if sd == 0:
        return float("nan")
    g3 = float((c ** 3).mean() / sd ** 3)
    g4 = float((c ** 4).mean() / sd ** 4)
    var = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2) / (t - 1)
    if var <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr_benchmark) / math.sqrt(var)))


def selection_hurdle(trial_srs: list[float], path_srs: list[float]) -> tuple[float, int, float]:
    """SR0: the Sharpe the best of N unskilled trials would show by luck.

    N is the number of logged trials (this one included) or the number of
    CPCV paths, whichever is larger. The variance pools the logged trial SRs
    with this run's path SRs, so a single configuration measured many ways
    cannot collapse the hurdle to the floor (bridge_audit's Attack 3).
    """
    pooled = np.asarray(list(trial_srs) + list(path_srs), dtype="float64")
    pooled = pooled[np.isfinite(pooled)]
    n = max(len(trial_srs), len(path_srs), 2)
    v = float(pooled.var(ddof=1)) if len(pooled) >= 2 else 0.0
    return expected_max_sharpe(n, v), n, v
