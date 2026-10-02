"""
Research layer: the part that decides whether a backtest result is believable.

    store       on-disk prices with a locked holdout and a data fingerprint
    costs       per-ticker, point-in-time round-trip cost (Corwin-Schultz spread)
    stats       clustered t, PSR at an effective sample size, selection hurdle
    ledger      every trial logged, hash-chained, counted; pre-registration
    experiment  CPCV + net hedged P&L + the gate, for every hypothesis
    events      helpers that turn prices into an Events table

Lessons imported from the crypto project (PROJECT_SYNTHESIS.md, section 6):
report the benchmark always, pre-register, cluster the errors, separate "no
edge" from "edge too small to pay", and never trust a test that cannot fail.
"""

from quantsys.research.config import load_config
from quantsys.research.experiment import Events, Experiment, pnl_matrices, report
from quantsys.research.ledger import LedgerError, TrialLedger
from quantsys.research.store import HoldoutLocked, PriceStore

__all__ = [
    "load_config", "Events", "Experiment", "pnl_matrices", "report",
    "LedgerError", "TrialLedger", "HoldoutLocked", "PriceStore",
]
