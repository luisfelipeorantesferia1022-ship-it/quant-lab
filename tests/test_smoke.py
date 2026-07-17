"""
End-to-end smoke test on synthetic tick data:

    ticks -> dollar bars -> FFD (+ d* search) -> EWMA vol -> CUSUM events
          -> triple barrier -> labels (directional AND meta modes)

Run:  py -m pytest tests/ -q      (or: py tests/test_smoke.py)
"""

import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from quantsys.data import dollar_bars
from quantsys.features import frac_diff_ffd, get_ffd_weights, find_min_ffd_order
from quantsys.labeling import (
    ewma_volatility, cusum_filter, add_vertical_barrier, get_events, get_bins,
)

RNG = np.random.default_rng(42)


def make_ticks(n=200_000, s0=100.0):
    """GBM-ish tick tape with clustered volatility, ~60 trading days."""
    ts = pd.date_range("2024-01-02", periods=n, freq="10s", tz="UTC")
    vol = 0.00012 * (1 + 2 * np.sin(np.linspace(0, 12, n)) ** 2)  # vol regimes
    px = s0 * np.exp(np.cumsum(RNG.normal(0, vol)))
    sz = RNG.lognormal(4, 1, n).round()
    return pd.DataFrame({"price": px, "size": sz}, index=ts)


def test_pipeline():
    ticks = make_ticks()

    # ---- Module 1a: dollar bars ------------------------------------------
    avg_daily_dollars = (ticks["price"] * ticks["size"]).sum() / 60
    bars = dollar_bars(ticks, dollars_per_bar=avg_daily_dollars / 50)
    assert {"open", "high", "low", "close", "vwap", "n_ticks"} <= set(bars.columns)
    assert bars.index.is_monotonic_increasing
    assert (bars["high"] >= bars["low"]).all()
    print(f"[bars]     {len(bars)} dollar bars from {len(ticks)} ticks")

    close = bars["close"]
    log_px = np.log(close)

    # ---- Module 1b: fractional differentiation ---------------------------
    w = get_ffd_weights(0.4, threshold=1e-4)
    assert w[0] == 1.0 and abs(w[1] + 0.4) < 1e-12  # w1 = -d
    fd = frac_diff_ffd(log_px, d=0.4, threshold=1e-4)
    assert fd.isna().sum() == len(w) - 1            # exactly the warm-up is NaN
    # d=0 must reproduce the input; d=1 must reproduce first differences
    assert np.allclose(frac_diff_ffd(log_px, 0.0).dropna(), log_px, atol=1e-12)
    d1 = frac_diff_ffd(log_px, 1.0).dropna()
    assert np.allclose(d1, log_px.diff().dropna(), atol=1e-12)

    d_star, diag = find_min_ffd_order(log_px, threshold=1e-4)
    print(f"[fracdiff] d* = {d_star}")
    print(diag[["adf_stat", "p_value", "corr_with_original"]]
          .iloc[::4].round(4).to_string())
    assert d_star is not None and d_star <= 1.0
    # memory must decay monotonically-ish with d
    assert diag["corr_with_original"].iloc[-1] < diag["corr_with_original"].iloc[1]

    # ---- Module 2: vol, events, triple barrier ---------------------------
    vol = ewma_volatility(close, span=50, horizon=pd.Timedelta(days=1))
    assert vol.dropna().min() > 0

    events_ts = cusum_filter(close, threshold=vol * 1.0)
    print(f"[cusum]    {len(events_ts)} events from {len(bars)} bars")
    assert 0 < len(events_ts) < len(bars)

    t1 = add_vertical_barrier(events_ts, close, pd.Timedelta(days=3))
    events = get_events(close, events_ts, pt_sl=(1.0, 1.0), trgt=vol,
                        min_ret=1e-5, t1=t1)
    assert (events["t1"] >= events.index).all()          # causality
    assert set(events["touch"]) <= {"pt", "sl", "vertical"}

    labels = get_bins(events, close)
    counts = labels["bin"].value_counts().to_dict()
    print(f"[labels]   directional bins: {counts}")
    assert set(counts) <= {-1, 0, 1}
    # pt touches must be labeled +1, sl touches -1
    assert (labels.loc[events["touch"] == "pt", "bin"] == 1).all()
    assert (labels.loc[events["touch"] == "sl", "bin"] == -1).all()

    # ---- Module 2 -> 3 handoff: meta-labeling mode -----------------------
    fake_side = pd.Series(RNG.choice([-1.0, 1.0], len(events)), index=events.index)
    meta_events = get_events(close, events_ts, pt_sl=(1.0, 2.0), trgt=vol,
                             min_ret=1e-5, t1=t1, side=fake_side)
    meta = get_bins(meta_events, close)
    mcounts = meta["bin"].value_counts().to_dict()
    print(f"[meta]     meta bins: {mcounts}")
    assert set(mcounts) <= {0, 1}
    # a random primary model should be right roughly half the time
    assert 0.25 < meta["bin"].mean() < 0.75

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    test_pipeline()
