"""
Johansen cointegration testing and pair scanning (Module 4).

Why Johansen and not correlation (or Engle-Granger)
---------------------------------------------------
Correlation measures co-movement of RETURNS — two random walks can be
highly correlated while drifting arbitrarily far apart, which is fatal
for a mean-reversion trade. Cointegration is the actual tradeable
property: a linear combination of the PRICE LEVELS that is stationary,
i.e. a spread that must come back.

Versus Engle-Granger two-step: Johansen (a) treats all legs
symmetrically instead of privileging an arbitrary dependent variable,
(b) tests cointegration RANK via eigenvalue decomposition of the VECM

    Δp_t = Π p_{t-1} + Σ Γ_i Δp_{t-i} + ε_t,      Π = α β'

where β's columns are the cointegrating vectors, and (c) extends beyond
pairs to baskets. The trace statistic tests H0: rank(Π) <= r
sequentially; the first non-rejected r is the estimated rank.

Practical notes
---------------
* Test LOG prices: a linear combination of logs is a (log) value of a
  ratio-hedged portfolio, and hedge ratios in log space are unitless.
* Cointegration is regime-dependent: pairs drift apart structurally
  (index rebalancing, M&A, business-model divergence). Scan results are
  a point-in-time snapshot to re-estimate on a schedule — never a
  one-off certification. The Kalman filter (kalman_beta.py) handles the
  slow drift; the scan handles admission/eviction.
* Multiple testing: scanning C(M, 2) pairs at 95% will admit ~5% of
  garbage by chance. Feed candidate counts into Module 5's DSR when
  evaluating the resulting strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

_SIG_COL = {"90%": 0, "95%": 1, "99%": 2}  # column layout of statsmodels cvt/cvm


@dataclass
class JohansenResult:
    """Container for one Johansen test on m series."""
    rank: int                       # estimated cointegration rank (trace test)
    trace_stats: np.ndarray         # LR trace statistic for H0: rank <= r
    trace_crits: np.ndarray         # critical values at chosen significance
    max_eig_stats: np.ndarray       # max-eigenvalue statistics (reported, not used for rank)
    max_eig_crits: np.ndarray
    eigenvectors: np.ndarray        # columns = cointegrating vectors (beta), strongest first
    eigenvalues: np.ndarray
    significance: str
    columns: list[str] = field(default_factory=list)

    @property
    def is_cointegrated(self) -> bool:
        return self.rank >= 1

    def hedge_vector(self) -> pd.Series:
        """Strongest cointegrating vector, normalized so the first leg
        has coefficient +1 (spread = p0 + Σ w_i p_i)."""
        v = self.eigenvectors[:, 0]
        return pd.Series(v / v[0], index=self.columns)


def johansen_test(
    log_prices: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
    significance: str = "95%",
) -> JohansenResult:
    """Run the Johansen test on m >= 2 (log-)price series.

    det_order : deterministic term in the VECM (0 = constant in the
                cointegrating relation — the usual choice for spreads
                with a nonzero mean; -1 = none; 1 = linear trend).
    k_ar_diff : lagged differences included (VAR lag - 1). 1 is a sane
                default for daily/dollar bars; check residual
                autocorrelation if in doubt.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    if significance not in _SIG_COL:
        raise ValueError(f"significance must be one of {list(_SIG_COL)}")
    x = log_prices.dropna()
    if x.shape[1] < 2:
        raise ValueError("Need at least two series.")
    if len(x) < 50:
        raise ValueError("Too few observations for a meaningful Johansen test.")

    res = coint_johansen(x.to_numpy(np.float64), det_order, k_ar_diff)
    col = _SIG_COL[significance]

    # Sequential trace procedure: the estimated rank is the FIRST r whose
    # H0 (rank <= r) is NOT rejected.
    rank = x.shape[1]
    for r in range(x.shape[1]):
        if res.lr1[r] < res.cvt[r, col]:
            rank = r
            break

    return JohansenResult(
        rank=rank,
        trace_stats=res.lr1,
        trace_crits=res.cvt[:, col],
        max_eig_stats=res.lr2,
        max_eig_crits=res.cvm[:, col],
        eigenvectors=res.evec,
        eigenvalues=res.eig,
        significance=significance,
        columns=list(x.columns),
    )


def scan_cointegrated_pairs(
    log_prices: pd.DataFrame,
    significance: str = "95%",
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> pd.DataFrame:
    """Test every pair of columns; return a ranked candidate table.

    Returns one row per pair:
        leg_x, leg_y     column names
        trace_stat       statistic for H0: rank = 0
        trace_crit       critical value at `significance`
        cointegrated     trace_stat > trace_crit
        hedge_ratio      h in  spread = log(x) - h * log(y)
        half_life_bars   OU half-life of that spread (np.inf if the
                         spread shows no mean reversion) — the bridge to
                         ou_process.py: a pair can pass Johansen yet
                         revert too slowly to trade after costs.

    Sorted by trace statistic, strongest evidence first.
    """
    from quantsys.statarb.ou_process import fit_ou_mle  # avoid import cycle

    rows = []
    for a, b in combinations(log_prices.columns, 2):
        pair = log_prices[[a, b]].dropna()
        res = johansen_test(pair, det_order, k_ar_diff, significance)
        w = res.hedge_vector()          # [1, w_b]  =>  spread = a + w_b * b
        hedge = -float(w.iloc[1])       # spread = a - hedge * b
        spread = pair[a] - hedge * pair[b]
        try:
            half_life = fit_ou_mle(spread, dt=1.0).half_life
        except ValueError:
            half_life = np.inf
        rows.append({
            "leg_x": a, "leg_y": b,
            "trace_stat": float(res.trace_stats[0]),
            "trace_crit": float(res.trace_crits[0]),
            "cointegrated": bool(res.trace_stats[0] > res.trace_crits[0]),
            "hedge_ratio": hedge,
            "half_life_bars": float(half_life),
        })
    return (pd.DataFrame(rows)
            .sort_values("trace_stat", ascending=False)
            .reset_index(drop=True))
