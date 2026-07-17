"""Module 4 — Statistical arbitrage: cointegration, OU spreads, Kalman hedging.

Implemented:

    johansen.py      Johansen VECM rank test + pairwise cointegration
                     scanner (trace statistic, hedge vectors, and the
                     OU half-life of each candidate spread).
    ou_process.py    Exact-discretization closed-form MLE for
                     (theta, mu, sigma); half-life and stationary-std
                     z-scores; exact OU simulator for tests.
    kalman_beta.py   Recursive Kalman filter for [beta, alpha] with
                     random-walk transition; innovation z-score as the
                     windowless spread signal.

Flow: scan (admission) -> Kalman (live hedge + innovation z)
      -> OU half-life (entry/exit timescales) -> Modules 2/3 label and
      size spread trades exactly like any other instrument -> Module 5
      validates with the same purged combinatorial machinery.
"""

from quantsys.statarb.johansen import (
    johansen_test,
    scan_cointegrated_pairs,
    JohansenResult,
)
from quantsys.statarb.ou_process import fit_ou_mle, ou_zscore, simulate_ou, OUParams
from quantsys.statarb.kalman_beta import KalmanHedgeRatio

__all__ = [
    "johansen_test",
    "scan_cointegrated_pairs",
    "JohansenResult",
    "fit_ou_mle",
    "ou_zscore",
    "simulate_ou",
    "OUParams",
    "KalmanHedgeRatio",
]
