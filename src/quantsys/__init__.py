"""
quantsys — Institutional-grade quantitative trading research engine.

Architecture (per López de Prado, "Advances in Financial Machine Learning"):

    data/      Module 1a: Ingestion + information-driven bar construction
    features/  Module 1b: Stationarity transforms (fractional differentiation)
    labeling/  Module 2 : Triple-barrier labeling, vol targeting, event filters
    models/    Module 2 : Primary predictors (XGBoost / LSTM)
    sizing/    Module 3 : Meta-labeling, Kelly sizing, risk parity
    statarb/   Module 4 : Johansen cointegration, OU spreads, Kalman betas
    backtest/  Module 5 : CPCV, purging/embargo, DSR/PSR

Design rules:
    * No look-ahead: every transform is strictly causal (point-in-time).
    * Vectorized numpy/pandas; loops only where path-dependence demands it.
    * No retail TA libraries. Every statistic is derived from first principles.
"""

__version__ = "0.1.0"
