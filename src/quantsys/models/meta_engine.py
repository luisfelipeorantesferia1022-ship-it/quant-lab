"""
Meta-labeling on top of a RULE (AFML 3.6, the canonical use).

`AlphaEngine` learns direction itself with XGBoost. Most real hypotheses
arrive the other way round: a rule already says "long this, now" (an oversold
bounce, a pair's spread at -2 sigma) and the open question is which of those
calls to take and how big. That is exactly what a meta-model is for:

    rule        -> side in {-1, +1}            (fixed, not learned)
    meta model  -> P(this call makes money)    (learned, calibrated)
    Kelly       -> size, 0 below the floor     (the veto)

Because the side is given rather than fitted, there is no primary model and no
inner cross-validation for it: the rule's calls are out-of-sample by
construction. The meta-model is uniqueness-weighted like WeightedAlphaEngine.

The rule alone is always evaluated beside this (size 1 on every call), so the
question "did the meta-model add anything" is answered by the same harness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantsys.labeling.uniqueness import average_uniqueness, sample_weights
from quantsys.models.weighted_engine import WeightedMetaModel
from quantsys.sizing.kelly import estimate_payoff_ratio, kelly_bet_size


class RuleMetaEngine:
    def __init__(self, kelly_fraction: float = 0.5, prob_floor: float = 0.55,
                 max_size: float = 1.0, weight_by_return: bool = True,
                 random_state: int | None = None):
        self.kelly_fraction = kelly_fraction
        self.prob_floor = prob_floor
        self.max_size = max_size
        self.weight_by_return = weight_by_return
        self.random_state = random_state
        self.meta: WeightedMetaModel | None = None
        self.payoff_ratio_ = 1.0
        self.ess_: float | None = None

    def fit(self, X: pd.DataFrame, ret: pd.Series, t1: pd.Series,
            side: pd.Series) -> "RuleMetaEngine":
        keep = (ret != 0) & side.notna()
        X, ret, t1, side = X.loc[keep], ret.loc[keep], t1.loc[keep], side.loc[keep]
        trade_ret = side * ret
        y = (trade_ret > 0).astype(int).to_numpy()

        u = average_uniqueness(t1.sort_index()).reindex(t1.index)
        self.ess_ = float(u.sum())
        w = sample_weights(t1, trade_ret if self.weight_by_return else None)
        w = w.reindex(t1.index).to_numpy(np.float64)

        s = side.to_numpy(np.float64)
        self.meta = WeightedMetaModel(random_state=self.random_state)
        self.meta.fit(X, s, np.where(s > 0, 1.0, 0.0), y, w)
        self.payoff_ratio_ = estimate_payoff_ratio(trade_ret)
        return self

    def predict(self, X: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
        if self.meta is None:
            raise RuntimeError("Call fit() first.")
        s = side.reindex(X.index).to_numpy(np.float64)
        p = self.meta.prob_correct(X, s, np.where(s > 0, 1.0, 0.0))
        size = kelly_bet_size(p, payoff_ratio=self.payoff_ratio_,
                              kelly_fraction=self.kelly_fraction,
                              prob_floor=self.prob_floor, max_size=self.max_size)
        return pd.DataFrame({"side": s, "p_meta": p, "size": size,
                             "position": s * size}, index=X.index)
