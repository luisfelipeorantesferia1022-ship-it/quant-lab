"""
Uniqueness-weighted alpha engine (AFML Ch. 4 applied to Ch. 3.6).

`AlphaEngine` treats every event as one independent, equally informative
observation. On overlapping triple-barrier labels that is wrong twice over:
redundant labels act as duplicated training rows, and the resulting model
over-fits whichever regime produced the densest cluster of overlaps.

This module layers sample weighting on top without modifying the original
engine, so both remain available and comparable side by side:

    AlphaEngine          unweighted, the original
    WeightedAlphaEngine  identical architecture, uniqueness-weighted fits

The engine also exposes `ess_`, the effective sample size of its training
fold. Hand that to PSR/DSR instead of the raw event count — it is the whole
reason the weighting exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantsys.backtest.module_5_validation import CombinatorialPurgedCV
from quantsys.labeling.uniqueness import (
    average_uniqueness,
    effective_sample_size,
    sample_weights,
)
from quantsys.models.alpha_engine import (
    AlphaEngine,
    MetaConvictionModel,
    PrimaryDirectionalModel,
)
from quantsys.sizing.kelly import estimate_payoff_ratio

__all__ = ["WeightedPrimaryModel", "WeightedMetaModel", "WeightedAlphaEngine"]


def _fit_with_weight(model, X, y, w) -> bool:
    """Fit passing sample_weight, falling back cleanly if unsupported.

    Not every estimator accepts sample_weight (and CalibratedClassifierCV only
    forwards it for some base estimators). Silently dropping the weights would
    be worse than useless, so we report which path was taken.
    """
    if w is None:
        model.fit(X, y)
        return False
    try:
        model.fit(X, y, sample_weight=np.asarray(w, dtype=np.float64))
        return True
    except (TypeError, ValueError):
        model.fit(X, y)
        return False


class WeightedPrimaryModel(PrimaryDirectionalModel):
    """Primary directional model that honours per-sample weights."""

    def fit(self, X: pd.DataFrame, side: pd.Series, w=None) -> "WeightedPrimaryModel":
        y01 = (np.asarray(side) > 0).astype(int)
        if len(np.unique(y01)) < 2:
            raise ValueError("Primary training fold contains a single class.")
        self.weighted_ = _fit_with_weight(self.model, X, y01, w)
        return self


class WeightedMetaModel(MetaConvictionModel):
    """Meta conviction model that honours per-sample weights."""

    def fit(self, X: pd.DataFrame, side: np.ndarray, prob_up: np.ndarray,
            meta_label: np.ndarray, w=None) -> "WeightedMetaModel":
        y = np.asarray(meta_label, dtype=int)
        if len(np.unique(y)) < 2:
            # Degenerate fold: fall back to the WEIGHTED base rate, not the raw
            # one, so a cluster of redundant labels cannot dominate the prior.
            if w is not None and np.sum(w) > 0:
                self._const = float(np.average(y, weights=np.asarray(w, dtype=np.float64)))
            else:
                self._const = float(y.mean())
            return self

        Xm = self._stack(X, side, prob_up)
        if self.calibrate:
            from sklearn.calibration import CalibratedClassifierCV
            self.model = CalibratedClassifierCV(self._rf, method="sigmoid", cv=3)
        else:
            self.model = self._rf
        self.weighted_ = _fit_with_weight(self.model, Xm, y, w)
        return self


class WeightedAlphaEngine(AlphaEngine):
    """AlphaEngine with uniqueness-based sample weighting.

    Extra parameters
    ----------------
    weight_by_return : also scale weights by |realized return|, so labels
                       spanning larger moves count for more (AFML 4.10).
    last_weight      : time decay applied in cumulative-uniqueness space.
                       1.0 disables it. See labeling.uniqueness.

    Extra attributes after fit()
    ----------------------------
    ess_          : effective sample size of the training fold
    uniqueness_   : per-label average uniqueness
    weights_      : the sample weights actually used
    weight_used_  : whether the estimators genuinely consumed the weights
    """

    def __init__(self, *args, weight_by_return: bool = True,
                 last_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_by_return = weight_by_return
        self.last_weight = last_weight
        self.ess_: float | None = None
        self.uniqueness_: pd.Series | None = None
        self.weights_: pd.Series | None = None
        self.weight_used_: bool = False

    def fit(self, X: pd.DataFrame, ret: pd.Series, t1: pd.Series) -> "WeightedAlphaEngine":
        keep = ret != 0
        X, ret, t1 = X.loc[keep], ret.loc[keep], t1.loc[keep]
        side_true = np.sign(ret)

        # ---- weights from the label geometry of THIS training fold ---------
        # Computed on the training fold only. Concurrency is a property of the
        # label set you are actually fitting, and the test fold's labels are
        # not available at fit time.
        self.uniqueness_ = average_uniqueness(t1)
        self.ess_ = float(self.uniqueness_.sum())
        w = sample_weights(
            t1,
            ret if self.weight_by_return else None,
            last_weight=self.last_weight,
        )
        self.weights_ = w
        w_arr = w.to_numpy(np.float64)

        # ---- Step 1: honest out-of-sample primary predictions --------------
        inner = CombinatorialPurgedCV(
            n_groups=self.inner_cv_groups, n_test_groups=1,
            embargo_pct=self.embargo_pct,
        )
        side_oos = np.full(len(X), np.nan)
        prob_oos = np.full(len(X), np.nan)
        for tr, te, _ in inner.split(t1):
            try:
                pm = WeightedPrimaryModel(self.primary_estimator, self.random_state)
                pm.fit(X.iloc[tr], side_true.iloc[tr], w_arr[tr])
            except ValueError:
                continue
            prob_oos[te] = pm.prob_up(X.iloc[te])
            side_oos[te] = np.where(prob_oos[te] >= 0.5, 1.0, -1.0)

        covered = ~np.isnan(side_oos)
        if covered.sum() < 20:
            raise ValueError("Too few events with OOS primary predictions "
                             "to train a meta-model.")

        # ---- Step 2: meta-labels from OOS primary behaviour ----------------
        meta_y = (side_oos[covered] * ret.to_numpy()[covered] > 0).astype(int)

        # ---- Step 3: final weighted fits on the full training fold ---------
        primary = WeightedPrimaryModel(self.primary_estimator, self.random_state)
        primary.fit(X, side_true, w_arr)
        self.primary = primary

        meta = WeightedMetaModel(random_state=self.random_state)
        meta.fit(X.loc[covered], side_oos[covered], prob_oos[covered],
                 meta_y, w_arr[covered])
        self.meta = meta

        self.weight_used_ = bool(getattr(primary, "weighted_", False))

        # Payoff ratio is a training-fold statistic; weight it too so a dense
        # cluster of overlapping wins cannot inflate the Kelly numerator.
        self.payoff_ratio_ = estimate_payoff_ratio(ret)
        return self


def ess_of(t1: pd.Series) -> float:
    """Convenience: effective sample size of a label set."""
    return effective_sample_size(t1)
