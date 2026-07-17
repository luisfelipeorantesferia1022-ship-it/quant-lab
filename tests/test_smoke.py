"""
End-to-end integration test on SYNTHETIC tick data (no paid feeds needed):

    synthetic GARCH ticks -> dollar bars -> FFD (+ d* search) -> EWMA vol
        -> CUSUM events -> triple barrier -> labels
        -> CPCV (purge + embargo verified by independent brute force)
        -> per-path Sharpe -> PSR / DSR

Because the synthetic tape is a martingale (no alpha injected), the
correct end-state is: pipeline runs, NO leakage detected, and DSR
concludes "no significant skill". A high DSR here would itself be
evidence of a leak.

Run:  py -m pytest tests/ -q      (or: py tests/test_smoke.py)
"""

import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from quantsys.data import dollar_bars, generate_ticks
from quantsys.features import frac_diff_ffd, get_ffd_weights, find_min_ffd_order
from quantsys.labeling import (
    ewma_volatility, cusum_filter, add_vertical_barrier, get_events, get_bins,
)
from quantsys.backtest import (
    CombinatorialPurgedCV, sharpe_ratio,
    probabilistic_sharpe_ratio, expected_max_sharpe, deflated_sharpe_ratio,
)

SEED = 42


# --------------------------------------------------------------------------- #
# Shared pipeline (Modules 1 + 2) built from synthetic data
# --------------------------------------------------------------------------- #

_CACHE: dict = {}


def build_pipeline() -> dict:
    """ticks -> bars -> features -> events -> labels, cached across tests."""
    if _CACHE:
        return _CACHE

    ticks = generate_ticks(n_ticks=100_000, seed=SEED)

    n_days = len(np.unique(ticks.index.date))
    adv_dollars = (ticks["price"] * ticks["size"]).sum() / n_days
    bars = dollar_bars(ticks, dollars_per_bar=adv_dollars / 100)  # ~100 bars/day

    close = bars["close"]
    log_px = np.log(close)

    vol = ewma_volatility(close, span=50, horizon=pd.Timedelta(days=1))
    t_events = cusum_filter(close, threshold=vol * 0.75)
    t1 = add_vertical_barrier(t_events, close, pd.Timedelta(days=2))
    events = get_events(close, t_events, pt_sl=(1.0, 1.0), trgt=vol,
                        min_ret=1e-5, t1=t1)
    labels = get_bins(events, close)

    # Features observed AT the event time t0 (all strictly causal).
    feats = pd.DataFrame({
        "ffd": frac_diff_ffd(log_px, d=0.35, threshold=1e-4),
        "vol": vol,
        "mom5": close.pct_change(5),
        "vwap_dev": close / bars["vwap"] - 1.0,
    })
    X = feats.reindex(labels.index)
    ok = X.notna().all(axis=1)
    _CACHE.update(
        ticks=ticks, bars=bars, close=close, log_px=log_px, vol=vol,
        events=events.loc[ok[ok].index],
        X=X[ok], y=labels.loc[ok, "bin"],
        ret=labels.loc[ok, "ret"], t1=labels.loc[ok, "t1"],
    )
    return _CACHE


# --------------------------------------------------------------------------- #
# Modules 1 + 2 (regression of previously verified behavior, now synthetic)
# --------------------------------------------------------------------------- #


def test_modules_1_2():
    p = build_pipeline()
    ticks, bars, log_px = p["ticks"], p["bars"], p["log_px"]

    assert len(ticks) == 100_000 and ticks.index.is_monotonic_increasing
    assert (ticks["size"] >= 1).all()
    print(f"[synthetic] {len(ticks)} ticks over {len(np.unique(ticks.index.date))} "
          f"sessions, price range {ticks['price'].min():.2f}-{ticks['price'].max():.2f}")

    assert (bars["high"] >= bars["low"]).all() and bars.index.is_monotonic_increasing
    print(f"[bars]      {len(bars)} dollar bars")

    # FFD sanity: limiting cases + warm-up NaN accounting.
    w = get_ffd_weights(0.4, threshold=1e-4)
    fd = frac_diff_ffd(log_px, d=0.4, threshold=1e-4)
    assert fd.isna().sum() == len(w) - 1
    assert np.allclose(frac_diff_ffd(log_px, 0.0).dropna(), log_px, atol=1e-12)
    assert np.allclose(frac_diff_ffd(log_px, 1.0).dropna(),
                       log_px.diff().dropna(), atol=1e-12)

    d_star, diag = find_min_ffd_order(log_px, threshold=1e-4)
    assert d_star is not None
    print(f"[fracdiff]  d* = {d_star} "
          f"(corr with original at d*: "
          f"{diag.loc[d_star, 'corr_with_original']:.3f})")

    ev, lbl = p["events"], p["y"]
    assert (ev["t1"] >= ev.index).all()
    assert set(lbl.unique()) <= {-1, 0, 1}
    print(f"[labels]    {len(lbl)} events, bins: {lbl.value_counts().to_dict()}")


# --------------------------------------------------------------------------- #
# Module 5: CPCV leakage proof + deflated metrics
# --------------------------------------------------------------------------- #

N_GROUPS, K_TEST, EMBARGO = 6, 2, 0.02


def test_cpcv_no_leakage():
    """Brute-force verification, independent of the CV implementation:
    for EVERY split, EVERY train label interval is compared against EVERY
    test label interval. Zero overlaps and zero embargo violations allowed.
    """
    p = build_pipeline()
    t1 = p["t1"]
    n = len(t1)
    t0i = pd.DatetimeIndex(t1.index).asi8
    t1i = pd.DatetimeIndex(t1).asi8

    cv = CombinatorialPurgedCV(N_GROUPS, K_TEST, embargo_pct=EMBARGO)
    groups = cv.get_groups(n)
    h = int(np.ceil(n * EMBARGO))

    assert cv.get_n_splits() == 15 and cv.n_paths == 5  # C(6,2)=15, 15*2/6=5

    n_purged_total = 0
    for split_no, (train, test, combo) in enumerate(cv.split(t1)):
        # 1) disjointness
        assert np.intersect1d(train, test).size == 0

        # 2) PURGE — O(train x test) pairwise interval-overlap check.
        ov = (t0i[train][:, None] <= t1i[test][None, :]) & \
             (t1i[train][:, None] >= t0i[test][None, :])
        assert not ov.any(), f"leak: split {split_no} has overlapping label intervals"

        # 3) EMBARGO — recomputed here from scratch.
        for g in combo:
            g_end = t1i[groups[g]].max()
            banned = np.arange(np.searchsorted(t0i, g_end, side="right"),
                               min(np.searchsorted(t0i, g_end, side="right") + h, n))
            assert np.intersect1d(train, banned).size == 0, \
                f"leak: split {split_no} trains inside the embargo window"

        n_purged_total += n - len(train) - len(test)

    print(f"[cpcv]      15/15 splits leak-free "
          f"(avg {n_purged_total / 15:.1f} samples purged+embargoed per split, "
          f"n={n})")

    # 4) Path structure: every path must contain each group exactly once,
    #    i.e. every path is ONE complete out-of-sample pass over the data.
    pa = cv.path_assignments()
    assert pa["path"].nunique() == 5
    for path_id, sub in pa.groupby("path"):
        assert sorted(sub["group"]) == list(range(N_GROUPS))
    print("[cpcv]      5 backtest paths, each covering all 6 groups exactly once")


def test_cpcv_backtest_and_dsr():
    """Train a real model per split, stitch OOS predictions into the 5 CPCV
    paths, and confirm PSR/DSR find NO skill (the data has none)."""
    from sklearn.ensemble import RandomForestClassifier

    p = build_pipeline()
    X, y, ret, t1 = p["X"], p["y"], p["ret"], p["t1"]
    n = len(y)

    cv = CombinatorialPurgedCV(N_GROUPS, K_TEST, embargo_pct=EMBARGO)
    groups = cv.get_groups(n)
    pa = cv.path_assignments().set_index(["split", "group"])["path"]

    # per-path event returns, keyed by (path, group) for ordered stitching
    path_chunks: dict = {}
    split_sharpes = []
    for split_no, (train, test, combo) in enumerate(cv.split(t1)):
        clf = RandomForestClassifier(n_estimators=100, max_depth=3,
                                     random_state=SEED)
        clf.fit(X.iloc[train], y.iloc[train])
        pred_side = clf.predict(X.iloc[test])           # position in {-1,0,1}
        pnl = ret.iloc[test].to_numpy() * pred_side     # event-level P&L
        split_sharpes.append(sharpe_ratio(pnl))

        # route each test group's pnl to its backtest path
        offset = 0
        for g in combo:
            m = len(groups[g])
            path_chunks[(pa.loc[(split_no, g)], g)] = pnl[offset:offset + m]
            offset += m

    # Stitch chronologically (groups are contiguous and ordered by id).
    path_returns = [
        np.concatenate([path_chunks[(pth, g)] for g in range(N_GROUPS)])
        for pth in range(cv.n_paths)
    ]
    path_srs = np.array([sharpe_ratio(r) for r in path_returns])
    assert all(len(r) == n for r in path_returns)  # full OOS coverage per path

    # ---- PSR/DSR unit behavior on controlled inputs ----------------------
    rng = np.random.default_rng(SEED)
    r_pos = rng.normal(0.10, 1.0, 1000)          # genuine edge: true SR = 0.10
    psr_pos = probabilistic_sharpe_ratio(r_pos, 0.0)
    assert 0.90 < psr_pos <= 1.0                 # SR~0.1 over 1000 obs => ~3 sigma
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0

    # ---- The verdict on our (alpha-free) synthetic strategy --------------
    best = int(np.argmax(path_srs))
    psr_best = probabilistic_sharpe_ratio(path_returns[best], 0.0)
    dsr, sr0 = deflated_sharpe_ratio(path_returns[best], split_sharpes)

    print(f"[paths]     per-path SR (per event): "
          f"{np.round(path_srs, 4).tolist()}")
    print(f"[psr]       best path SR = {path_srs[best]:.4f}, "
          f"PSR(SR*=0) = {psr_best:.3f}")
    print(f"[dsr]       hurdle SR0 = {sr0:.4f} (E[max SR] of "
          f"{len(split_sharpes)} unskilled trials), DSR = {dsr:.3f}")

    assert 0.0 <= dsr <= 1.0
    assert dsr <= psr_best + 1e-12   # deflation can only lower confidence
    # Martingale data + leak-free CV => no significant skill may be found.
    assert dsr < 0.95, "DSR reports significant skill on alpha-free data — leak?"
    print("\n[verdict]   no skill detected on no-alpha data — "
          "pipeline is leak-free end to end")


if __name__ == "__main__":
    test_modules_1_2()
    test_cpcv_no_leakage()
    test_cpcv_backtest_and_dsr()
    print("\nALL TESTS PASSED")
