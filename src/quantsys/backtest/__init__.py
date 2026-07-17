"""Module 5 — Combinatorial Purged CV & deflated performance metrics.

Implemented in `module_5_validation.py`:

    CombinatorialPurgedCV   N-group CPCV with interval purging and
                            post-test embargo; k=1 recovers PurgedKFold.
                            C(N,k)*k/N full backtest paths per run.
    probabilistic_sharpe_ratio / deflated_sharpe_ratio
                            Sharpe inference under non-normal returns and
                            multiple-testing selection bias.

Still planned:
    stats_report.py         per-path drawdown/turnover/capacity report.
"""

from quantsys.backtest.module_5_validation import (
    CombinatorialPurgedCV,
    sharpe_ratio,
    probabilistic_sharpe_ratio,
    expected_max_sharpe,
    deflated_sharpe_ratio,
)

__all__ = [
    "CombinatorialPurgedCV",
    "sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
]
