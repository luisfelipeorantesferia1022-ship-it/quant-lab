"""Module 3 — Conviction-based position sizing.

Implemented in `kelly.py`:

    kelly_bet_size          fractional Kelly with conviction veto and cap.
    estimate_payoff_ratio   fold-level avg-win/avg-loss for the Kelly b.

(The meta-model itself lives in models.alpha_engine.MetaConvictionModel —
it is trained jointly with the primary and belongs to the engine.)

Still planned:
    risk_parity.py          convex equal-risk-contribution weights (cvxpy)
                            on a Ledoit-Wolf shrunk covariance;
                            Black-Litterman with meta-model views.
"""

from quantsys.sizing.kelly import kelly_bet_size, estimate_payoff_ratio

__all__ = ["kelly_bet_size", "estimate_payoff_ratio"]
