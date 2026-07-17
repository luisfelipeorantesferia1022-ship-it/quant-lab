"""Module 2b — Primary predictive models (NEXT UP).

Planned components:

    primary_xgb.py    XGBoost classifier on tabular features
                      (FFD price series, microstructural features,
                      vol-regime features). Trained on triple-barrier
                      labels with sample weights from label uniqueness
                      (AFML Ch. 4) — overlapping labels are NOT IID and
                      must be down-weighted.

    primary_lstm.py   Sequence model over per-event windows of
                      microstructural features (order-flow imbalance,
                      Kyle's lambda, VPIN). Same label/weight contract.

    feature_importance.py
                      MDI/MDA/SFI importance under purged CV — feature
                      selection with the same leakage discipline as
                      backtesting.

Contract: every model exposes fit(X, y, sample_weight) / predict_proba(X)
so Module 3's meta-labeler can wrap any primary model uniformly.
"""
