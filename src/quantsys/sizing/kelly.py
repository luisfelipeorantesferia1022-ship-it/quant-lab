"""
Kelly-criterion bet sizing from meta-model conviction (Module 3).

The meta-model answers "P(this signal is correct) = p". Kelly converts
that edge into a growth-optimal stake for a binary-outcome bet with
payoff ratio b (avg win / avg loss):

    f* = p - (1 - p) / b          (fraction of capital, f* <= 1)

Three institutional guardrails on top of raw Kelly:

    VETO       p below `prob_floor` => size exactly 0. The meta-model's
               core job is *filtering* the primary model's signals; a
               low-conviction trade is not a small trade, it is NO trade
               (turnover and costs eat marginal edges).

    FRACTION   Full Kelly assumes p and b are known exactly and the
               horizon is infinite; estimation error makes full Kelly
               violently over-bet (the growth curve is asymmetric: over-
               betting destroys capital faster than under-betting forgoes
               it). Institutions run 0.25-0.50x Kelly.

    CAP        `max_size` bounds any single bet — capacity and risk
               limits exist regardless of how confident a model feels.

All functions are vectorized over arrays of probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_payoff_ratio(returns: np.ndarray | pd.Series) -> float:
    """b = (average win) / (average loss magnitude) from realized event
    returns — estimated on TRAINING data only (a fold-level statistic,
    never a full-sample one).

    With symmetric triple barriers b lands near 1; asymmetric barriers
    (e.g. pt_sl=(2,1)) push it materially away from 1, which is exactly
    when feeding b into Kelly matters.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[~np.isnan(r)]
    wins, losses = r[r > 0], r[r < 0]
    if len(wins) == 0 or len(losses) == 0:
        return 1.0  # degenerate fold — neutral default
    return float(wins.mean() / -losses.mean())


def kelly_bet_size(
    p: np.ndarray | pd.Series | float,
    payoff_ratio: float = 1.0,
    kelly_fraction: float = 0.5,
    prob_floor: float = 0.55,
    max_size: float = 1.0,
) -> np.ndarray:
    """Map meta-model probabilities to position sizes in [0, max_size].

    size = clip( kelly_fraction * max(0, p - (1-p)/b), 0, max_size )
    with size := 0 wherever p < prob_floor (the veto).

    Note the output is a *magnitude*; the trade's sign comes from the
    primary model's side. Direction and conviction stay separated all
    the way through — that is the point of meta-labeling.
    """
    if not 0.0 < payoff_ratio:
        raise ValueError("payoff_ratio must be positive.")
    if not 0.0 <= kelly_fraction <= 1.0:
        raise ValueError("kelly_fraction in [0, 1] (full Kelly = 1 is already aggressive).")

    p_arr = np.atleast_1d(np.asarray(p, dtype=np.float64))
    f_star = p_arr - (1.0 - p_arr) / payoff_ratio     # raw Kelly fraction
    size = np.clip(kelly_fraction * np.maximum(f_star, 0.0), 0.0, max_size)
    size[p_arr < prob_floor] = 0.0                     # conviction veto
    size[np.isnan(p_arr)] = 0.0                        # no probability => no trade
    return size
