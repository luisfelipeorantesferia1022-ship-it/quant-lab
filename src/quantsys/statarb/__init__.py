"""Module 4 — Statistical arbitrage subsystem (NEXT UP).

Planned components:

    johansen.py       Johansen cointegration test (statsmodels
                      coint_johansen) with trace/max-eig statistics —
                      finds the cointegrating VECTOR, not a correlation.

    ou_process.py     Fit dX = θ(μ - X)dt + σ dW to the spread by OLS on
                      the discretized AR(1) form; half-life = ln(2)/θ
                      sets entry/exit z-score lookbacks dynamically.

    kalman_beta.py    Kalman filter with state = [β_t, α_t], random-walk
                      transition, observation y_t = β_t x_t + α_t + ε.
                      Recursive per-tick hedge-ratio updates without
                      refitting a rolling OLS (which lags and chatters).
"""
