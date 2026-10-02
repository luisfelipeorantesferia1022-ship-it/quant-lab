"""Module 2b — Primary directional model + meta-labeling engine.

Implemented in `alpha_engine.py`:

    PrimaryDirectionalModel   XGBoost (sklearn-GBM fallback) side predictor.
    MetaConvictionModel       Calibrated RandomForest P(signal correct).
    AlphaEngine               Orchestrator: inner purged K-fold for honest
                              meta-labels, Kelly-sized positions out.

Still planned:
    primary_lstm.py           sequence model over microstructural windows.
    feature_importance.py     MDI/MDA/SFI under purged CV.
"""

from quantsys.models.weighted_engine import (
    WeightedAlphaEngine,
    WeightedPrimaryModel,
    WeightedMetaModel,
)
from quantsys.models.meta_engine import RuleMetaEngine
from quantsys.models.alpha_engine import (
    AlphaEngine,
    PrimaryDirectionalModel,
    MetaConvictionModel,
    default_primary_model,
)

__all__ = [
    "AlphaEngine",
    "PrimaryDirectionalModel",
    "MetaConvictionModel",
    "default_primary_model",
    "WeightedAlphaEngine",
    "WeightedPrimaryModel",
    "WeightedMetaModel",
    "RuleMetaEngine",
]
