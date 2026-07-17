"""
Modules 2b + 3 — The dual-model alpha engine (AFML meta-labeling, Ch. 3.6).

Architecture
------------
                 features X
                     |
        +------------+-------------+
        |                          |
   PRIMARY model              META model
   (XGBoost)                  (RandomForest, calibrated)
   predicts SIDE {-1,+1}      predicts P(primary is correct)
        |                          |
        +-----------+--------------+
                    |
          position = side * kelly_bet_size(p_meta)

Why two models instead of one
-----------------------------
A single model must simultaneously learn direction AND reliability, and
its probability output conflates both. Splitting them:

  * The primary model can be high-recall (catch moves) without its false
    positives costing money — the meta-model filters them (precision).
  * The meta-model solves a BINARY, better-balanced problem ("will this
    particular signal pay?"), which is far easier to calibrate — and
    calibrated probabilities are exactly what Kelly sizing needs.
  * Sizing errors are decoupled from direction errors: you can improve
    capital allocation without retraining the signal, and vice versa.

The leakage trap this file explicitly avoids
--------------------------------------------
The meta-model must be trained on the primary model's OUT-OF-SAMPLE
behavior. If you fit the primary on the training fold and then meta-label
its IN-SAMPLE predictions, the meta-model learns to trust a primary that
looks far more accurate than it will ever be live — the meta probability
becomes systematically inflated and Kelly over-bets. `AlphaEngine.fit`
therefore runs an INNER purged K-fold (CombinatorialPurgedCV with k=1)
on the training fold to generate honest primary predictions, and only
then builds meta-labels.

Meta-label construction
-----------------------
Events come from SYMMETRIC triple barriers (pt_sl=(1,1)), whose first-
touch time t1 is side-independent: flipping the side just flips the sign
of the realized return. Hence

    meta_label_i = 1{ side_hat_i * ret_i > 0 }

is exactly the {0,1} triple-barrier outcome for the primary's bet, with
no need to re-run the barrier search per candidate side. (For asymmetric
barriers, re-run labeling.get_events(side=side_hat) instead.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantsys.backtest.module_5_validation import CombinatorialPurgedCV
from quantsys.sizing.kelly import estimate_payoff_ratio, kelly_bet_size

# --------------------------------------------------------------------------- #
# Primary model — directional signal
# --------------------------------------------------------------------------- #


def default_primary_model(random_state: int | None = None):
    """XGBoost classifier if available, else sklearn's histogram GBM
    (same algorithm family; keeps the engine dependency-tolerant).

    Shallow trees + strong subsampling: financial signal-to-noise is so
    low that anything deeper memorizes noise (AFML Ch. 6 — overfitting
    is the default outcome, not the exception).
    """
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.10,
            subsample=0.80, colsample_bytree=0.80,
            eval_metric="logloss", random_state=random_state,
        )
    except ImportError:  # pragma: no cover
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=100, max_depth=3, learning_rate=0.10,
            random_state=random_state,
        )


class PrimaryDirectionalModel:
    """Thin wrapper that owns the {-1,+1} <-> {0,1} label mapping
    (XGBoost requires non-negative class ids) and exposes:

        predict_side(X)  -> {-1, +1}
        prob_up(X)       -> P(side == +1)
    """

    def __init__(self, estimator=None, random_state: int | None = None):
        self.model = estimator if estimator is not None else default_primary_model(random_state)

    def fit(self, X: pd.DataFrame, side: pd.Series) -> "PrimaryDirectionalModel":
        y01 = (np.asarray(side) > 0).astype(int)
        if len(np.unique(y01)) < 2:
            raise ValueError("Primary training fold contains a single class.")
        self.model.fit(X, y01)
        return self

    def prob_up(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict_side(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(self.prob_up(X) >= 0.5, 1.0, -1.0)


# --------------------------------------------------------------------------- #
# Meta model — conviction
# --------------------------------------------------------------------------- #


class MetaConvictionModel:
    """RandomForest on [features, primary side, primary confidence] ->
    calibrated P(primary signal is correct).

    Calibration (Platt sigmoid) is not optional garnish: raw RF vote
    fractions are poorly calibrated, and Kelly converts probability
    errors into position-size errors LINEARLY. Feeding uncalibrated
    probabilities to Kelly systematically over-bets exactly when the
    model is most overconfident.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 4,
                 calibrate: bool = True, random_state: int | None = None):
        self.calibrate = calibrate
        self.random_state = random_state
        self._const: float | None = None  # fallback when labels degenerate
        from sklearn.ensemble import RandomForestClassifier
        self._rf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=5,          # leaf floor: variance control on small folds
            class_weight="balanced_subsample",
            random_state=random_state,
        )
        self.model = None

    @staticmethod
    def _stack(X: pd.DataFrame, side: np.ndarray, prob_up: np.ndarray) -> pd.DataFrame:
        """Meta feature matrix: original features + the primary's output.
        `p_side` is the primary's confidence IN ITS OWN CALL (max of the
        two class probabilities, re-expressed for the chosen side)."""
        Xm = X.copy()
        Xm["side_hat"] = side
        Xm["p_side"] = np.where(side > 0, prob_up, 1.0 - prob_up)
        return Xm

    def fit(self, X: pd.DataFrame, side: np.ndarray, prob_up: np.ndarray,
            meta_label: np.ndarray) -> "MetaConvictionModel":
        y = np.asarray(meta_label, dtype=int)
        if len(np.unique(y)) < 2:
            # Degenerate fold (all signals right, or all wrong): no
            # classifier can be fit; fall back to the base rate.
            self._const = float(y.mean())
            return self
        Xm = self._stack(X, side, prob_up)
        if self.calibrate:
            from sklearn.calibration import CalibratedClassifierCV
            self.model = CalibratedClassifierCV(self._rf, method="sigmoid", cv=3)
        else:
            self.model = self._rf
        self.model.fit(Xm, y)
        return self

    def prob_correct(self, X: pd.DataFrame, side: np.ndarray,
                     prob_up: np.ndarray) -> np.ndarray:
        if self._const is not None:
            return np.full(len(X), self._const)
        return self.model.predict_proba(self._stack(X, side, prob_up))[:, 1]


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #


class AlphaEngine:
    """Primary direction + meta conviction + Kelly size, leak-free.

    Usage per CV fold (all inputs are the TRAINING fold's slices):

        engine = AlphaEngine(random_state=0).fit(X_tr, ret_tr, t1_tr)
        out    = engine.predict(X_te)   # DataFrame[side, p_meta, size, position]
        pnl    = out["position"] * ret_te

    Parameters
    ----------
    inner_cv_groups : folds of the inner purged K-fold used to produce
                      out-of-sample primary predictions for meta-labeling.
    embargo_pct     : embargo passed to the inner CV.
    kelly_fraction, prob_floor, max_size : see sizing.kelly_bet_size.
    """

    def __init__(
        self,
        primary_estimator=None,
        inner_cv_groups: int = 3,
        embargo_pct: float = 0.02,
        kelly_fraction: float = 0.5,
        prob_floor: float = 0.55,
        max_size: float = 1.0,
        random_state: int | None = None,
    ):
        self.primary_estimator = primary_estimator
        self.inner_cv_groups = inner_cv_groups
        self.embargo_pct = embargo_pct
        self.kelly_fraction = kelly_fraction
        self.prob_floor = prob_floor
        self.max_size = max_size
        self.random_state = random_state

        self.primary: PrimaryDirectionalModel | None = None
        self.meta: MetaConvictionModel | None = None
        self.payoff_ratio_: float = 1.0

    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, ret: pd.Series, t1: pd.Series) -> "AlphaEngine":
        """X, ret, t1: aligned on event index t0, chronologically sorted.

        ret is the realized (side=1) triple-barrier return; its sign is
        the directional label, its interaction with the predicted side is
        the meta-label; t1 drives the inner CV's purging.
        """
        # Zero-return events carry no directional information — drop.
        keep = ret != 0
        X, ret, t1 = X.loc[keep], ret.loc[keep], t1.loc[keep]
        side_true = np.sign(ret)

        # ---- Step 1: honest primary predictions on the training fold ----
        # Inner purged K-fold (k=1 CPCV). Each event gets exactly one
        # out-of-sample prediction from a primary fitted on purged,
        # embargoed data — the meta-model never sees in-sample skill.
        inner = CombinatorialPurgedCV(
            n_groups=self.inner_cv_groups, n_test_groups=1,
            embargo_pct=self.embargo_pct,
        )
        side_oos = np.full(len(X), np.nan)
        prob_oos = np.full(len(X), np.nan)
        for tr, te, _ in inner.split(t1):
            try:
                pm = PrimaryDirectionalModel(self.primary_estimator, self.random_state)
                pm.fit(X.iloc[tr], side_true.iloc[tr])
            except ValueError:
                continue  # degenerate inner fold (single class) — leave NaN
            prob_oos[te] = pm.prob_up(X.iloc[te])
            side_oos[te] = np.where(prob_oos[te] >= 0.5, 1.0, -1.0)

        # Events without an OOS prediction (skipped inner fold) must be
        # EXCLUDED from meta training, not silently labeled 0.
        covered = ~np.isnan(side_oos)
        if covered.sum() < 20:
            raise ValueError("Too few events with OOS primary predictions "
                             "to train a meta-model.")

        # ---- Step 2: meta-labels from OOS primary behavior --------------
        # 1 iff the (symmetric-barrier) trade in the OOS-predicted
        # direction was profitable. See module docstring for why this is
        # exact under symmetric barriers.
        meta_y = (side_oos[covered] * ret.to_numpy()[covered] > 0).astype(int)

        # ---- Step 3: final fits on the full training fold ---------------
        self.primary = PrimaryDirectionalModel(
            self.primary_estimator, self.random_state
        ).fit(X, side_true)

        self.meta = MetaConvictionModel(random_state=self.random_state).fit(
            X.loc[covered], side_oos[covered], prob_oos[covered], meta_y
        )

        # Payoff ratio for Kelly — a training-fold statistic.
        self.payoff_ratio_ = estimate_payoff_ratio(ret)
        return self

    # ------------------------------------------------------------------ #

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Signals for unseen events.

        Returns DataFrame[side, p_meta, size, position]:
            side     in {-1, +1}   primary direction
            p_meta   in [0, 1]     calibrated P(signal correct)
            size     in [0, max]   Kelly magnitude (0 = vetoed)
            position = side * size — the tradeable output
        """
        if self.primary is None:
            raise RuntimeError("Call fit() first.")
        prob_up = self.primary.prob_up(X)
        side = np.where(prob_up >= 0.5, 1.0, -1.0)
        p_meta = self.meta.prob_correct(X, side, prob_up)
        size = kelly_bet_size(
            p_meta,
            payoff_ratio=self.payoff_ratio_,
            kelly_fraction=self.kelly_fraction,
            prob_floor=self.prob_floor,
            max_size=self.max_size,
        )
        return pd.DataFrame(
            {"side": side, "p_meta": p_meta, "size": size, "position": side * size},
            index=X.index,
        )
