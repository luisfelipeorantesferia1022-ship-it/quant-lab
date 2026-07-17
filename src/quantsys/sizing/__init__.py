"""Module 3 — Meta-labeling, Kelly sizing, portfolio risk allocation (NEXT UP).

Planned components:

    meta_model.py     RandomForest trained on {0,1} meta-labels from
                      labeling.get_bins(side=primary_side). Its calibrated
                      P(correct) is the system's conviction score.
                      Calibration (isotonic/Platt under purged CV) is
                      mandatory before Kelly — raw RF probabilities are
                      poorly calibrated and Kelly is unforgiving of that.

    kelly.py          Fractional Kelly from (p, payoff ratio b):
                      f* = p - (1-p)/b, scaled by a Kelly fraction
                      (0.25-0.5x; full Kelly assumes exact p and infinite
                      horizon — neither holds) and capped by capacity/
                      liquidity constraints.

    risk_parity.py    Convex risk-parity weights via cvxpy (equal risk
                      contributions on a Ledoit-Wolf shrunk covariance);
                      Black-Litterman as the alternative when the meta-
                      model's conviction is expressed as views.
"""
