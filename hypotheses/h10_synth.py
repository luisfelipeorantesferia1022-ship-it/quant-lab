"""Synthetic bars for H10 machinery checks (no real data).

The path is one continuous random walk on the 0.25 tick grid, sampled 12
times a minute; each 1m bar's open, high, low and close come from that path
and each bar opens where the last one closed. So it is a true martingale and
a bar's wick is a price the path actually traded, as in real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def random_walk_bars(n_days=300, seed=0, start_price=10000.0, sub=12, cid=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2030-01-07", periods=n_days)
    rows = []
    px = start_price
    for d in days:
        t0 = (d - pd.Timedelta(days=1)).replace(hour=18)
        ts = pd.date_range(t0, periods=23 * 60, freq="min")   # 18:00 .. 16:59
        steps = rng.choice([-0.25, 0.25], size=(len(ts), sub))
        path = px + np.cumsum(steps.ravel()).reshape(len(ts), sub)
        o = np.r_[px, path[:-1, -1]]
        c = path[:, -1]
        h = np.maximum(path.max(axis=1), o)
        l = np.minimum(path.min(axis=1), o)
        px = c[-1]
        rows.append(pd.DataFrame({"ts_et": ts.tz_localize("America/New_York"), "trading_day": d,
                                  "instrument_id": cid, "open": o, "high": h, "low": l, "close": c,
                                  "volume": 100, "in_v0": True}))
    return pd.concat(rows, ignore_index=True)
