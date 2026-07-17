"""Module 5 — Combinatorially purged cross-validation & deflated metrics (NEXT UP).

Planned components:

    purged_kfold.py   PurgedKFold: drops any training sample whose label
                      interval [t0, t1] overlaps a test interval (purge),
                      plus an embargo window after each test block to kill
                      serial-correlation leakage. Consumes exactly the
                      (t0, t1) structure emitted by labeling.get_events.

    cpcv.py           Combinatorial Purged CV (AFML Ch. 12): N groups,
                      k test groups per split => C(N, k) splits =>
                      C(N, k) * k / N full backtest PATHS, giving a
                      distribution of Sharpe ratios instead of a single
                      cherry-pickable number.

    metrics.py        Probabilistic Sharpe Ratio PSR(SR*) accounting for
                      skew/kurtosis and track length; Deflated Sharpe
                      Ratio using the expected max SR of N independent
                      trials (Bailey & López de Prado 2014) — the
                      selection-bias penalty for having tried N configs.
"""
