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


# --------------------------------------------------------------------------- #
# Modules 2b + 3: dual-model engine (primary XGB + meta RF + Kelly) under CPCV
# --------------------------------------------------------------------------- #


def test_kelly_sizing_units():
    from quantsys.sizing import kelly_bet_size, estimate_payoff_ratio

    # No edge => no bet; edge grows monotonically; veto floors low conviction.
    assert kelly_bet_size(0.50, prob_floor=0.0)[0] == 0.0
    s6, s7 = kelly_bet_size(0.60, prob_floor=0.0)[0], kelly_bet_size(0.70, prob_floor=0.0)[0]
    assert 0.0 < s6 < s7
    assert kelly_bet_size(0.60, prob_floor=0.65)[0] == 0.0        # vetoed
    assert kelly_bet_size(0.99, max_size=0.25)[0] == 0.25         # capped
    assert kelly_bet_size(np.nan)[0] == 0.0                       # no prob, no trade
    # f* = p - (1-p)/b at half Kelly: p=0.6, b=2 => f*=0.4 => 0.2
    assert np.isclose(kelly_bet_size(0.60, payoff_ratio=2.0, prob_floor=0.0)[0], 0.2)
    # payoff ratio from symmetric-ish returns lands near 1
    rng = np.random.default_rng(SEED)
    assert 0.7 < estimate_payoff_ratio(rng.normal(0, 0.01, 4000)) < 1.3
    print("[kelly]     unit checks passed (monotonic, veto, cap, payoff ratio)")


def test_alpha_engine_cpcv_dsr():
    """Full dual-model architecture inside the outer CPCV loop:
    per split, AlphaEngine runs its OWN inner purged K-fold on the
    training fold (honest meta-labels), then emits Kelly-sized positions
    for the test fold. Expectation on martingale data: DSR ~ 0."""
    from quantsys.models import AlphaEngine

    p = build_pipeline()
    X, ret, t1 = p["X"], p["ret"], p["t1"]
    n = len(ret)

    cv = CombinatorialPurgedCV(N_GROUPS, K_TEST, embargo_pct=EMBARGO)
    groups = cv.get_groups(n)
    pa = cv.path_assignments().set_index(["split", "group"])["path"]

    path_chunks: dict = {}
    split_sharpes, veto_rates, sizes_all = [], [], []
    for split_no, (train, test, combo) in enumerate(cv.split(t1)):
        engine = AlphaEngine(random_state=SEED).fit(
            X.iloc[train], ret.iloc[train], t1.iloc[train]
        )
        out = engine.predict(X.iloc[test])

        assert set(np.unique(out["side"])) <= {-1.0, 1.0}
        assert out["p_meta"].between(0, 1).all()
        assert out["size"].between(0, engine.max_size).all()
        # veto correctness: below the floor, size must be exactly zero
        assert (out.loc[out["p_meta"] < engine.prob_floor, "size"] == 0).all()
        # position = side * size, always
        assert np.allclose(out["position"], out["side"] * out["size"])

        pnl = (out["position"].to_numpy() * ret.iloc[test].to_numpy())
        split_sharpes.append(sharpe_ratio(pnl))
        veto_rates.append(float((out["size"] == 0).mean()))
        sizes_all.append(out["size"].to_numpy())

        offset = 0
        for g in combo:
            m = len(groups[g])
            path_chunks[(pa.loc[(split_no, g)], g)] = pnl[offset:offset + m]
            offset += m

    path_returns = [
        np.concatenate([path_chunks[(pth, g)] for g in range(N_GROUPS)])
        for pth in range(cv.n_paths)
    ]
    path_srs = np.array([sharpe_ratio(r) for r in path_returns])
    assert all(len(r) == n for r in path_returns)

    veto_rate = float(np.mean(veto_rates))
    active_sizes = np.concatenate(sizes_all)
    active_sizes = active_sizes[active_sizes > 0]

    best = int(np.argmax(path_srs))
    psr_best = probabilistic_sharpe_ratio(path_returns[best], 0.0)
    dsr, sr0 = deflated_sharpe_ratio(path_returns[best], split_sharpes)

    print(f"[engine]    avg veto rate: {veto_rate:.1%} of signals sized to zero")
    if active_sizes.size:
        print(f"[engine]    active bet sizes: mean {active_sizes.mean():.3f}, "
              f"max {active_sizes.max():.3f} (of max_size 1.0)")
    print(f"[paths]     dual-model per-path SR: {np.round(path_srs, 4).tolist()}")
    print(f"[psr]       best path SR = {path_srs[best]:.4f}, "
          f"PSR(SR*=0) = {psr_best:.3f}")
    print(f"[dsr]       hurdle SR0 = {sr0:.4f}, FINAL DSR = {dsr:.3f}")

    assert 0.0 < veto_rate < 1.0        # meta-model is filtering, not rubber-stamping
    assert 0.0 <= dsr <= 1.0 and dsr <= psr_best + 1e-12
    assert dsr < 0.95, "DSR claims skill on alpha-free data — leakage in the engine?"
    print("\n[verdict]   dual-model engine runs leak-free end to end; "
          "DSR correctly finds no skill in no-alpha data")


# --------------------------------------------------------------------------- #
# Module 4: statistical arbitrage (Johansen / OU / Kalman)
# --------------------------------------------------------------------------- #


def test_statarb_module():
    from quantsys.statarb import (
        johansen_test, scan_cointegrated_pairs,
        fit_ou_mle, simulate_ou, KalmanHedgeRatio,
    )

    # NOT default_rng(SEED): generate_ticks(seed=SEED) consumes the same
    # PCG64 stream, so reusing it here would rebuild leg C from the very
    # shocks that drive leg A — a spuriously cointegrated "impostor".
    # (Johansen caught exactly this during development.)
    rng = np.random.default_rng(SEED + 1234)

    # ---- OU MLE recovers known parameters (exact simulator fixture) ------
    true_theta, true_mu, true_sigma = 0.10, 2.0, 0.30
    path = simulate_ou(true_theta, true_mu, true_sigma, x0=2.0, n=5000, seed=SEED)
    ou = fit_ou_mle(path, dt=1.0)
    assert abs(ou.theta - true_theta) / true_theta < 0.20
    assert abs(ou.mu - true_mu) < 0.10
    assert abs(ou.sigma - true_sigma) / true_sigma < 0.10
    assert np.isclose(ou.half_life, np.log(2) / ou.theta)
    print(f"[ou]        recovered theta={ou.theta:.4f} (true {true_theta}), "
          f"mu={ou.mu:.3f} (true {true_mu}), sigma={ou.sigma:.3f} "
          f"(true {true_sigma}), half-life={ou.half_life:.1f} bars")

    # negative control: a pure random walk must NOT look tradeable
    rw = np.cumsum(rng.normal(0, 0.3, 5000))
    try:
        assert fit_ou_mle(rw, dt=1.0).half_life > 500  # essentially no reversion
    except ValueError:
        pass  # equally acceptable: "not mean-reverting" refusal
    print("[ou]        random-walk negative control rejected")

    # ---- Johansen scan on a 3-asset universe built on PIPELINE bars ------
    # A: Module 1's dollar-bar log closes (real pipeline output).
    # B: true cointegrated partner (logB = 1.5*logA + const + fast OU).
    #    Scale matters: the OU spread's stationary std (~0.5%) must be
    #    SMALL relative to the common trend's total variation (~4% log
    #    range), else B is dominated by its stationary component and
    #    "B alone is stationary" pollutes every pair containing B.
    # C: impostor — an independent random walk with similar vol.
    p = build_pipeline()
    log_a = p["log_px"]
    ou_noise = simulate_ou(0.15, 0.0, 0.0028, x0=0.0, n=len(log_a), seed=SEED + 1)
    log_b = 1.5 * log_a + 0.8 + ou_noise
    log_c = pd.Series(
        log_a.iloc[0] + np.cumsum(rng.normal(0, log_a.diff().std(), len(log_a))),
        index=log_a.index,
    )
    universe = pd.DataFrame({"A": log_a, "B": log_b, "C": log_c})

    jr = johansen_test(universe[["A", "B"]])
    assert jr.is_cointegrated
    scan = scan_cointegrated_pairs(universe)
    scan_ab = scan[(scan["leg_x"] == "A") & (scan["leg_y"] == "B")].iloc[0]
    assert scan_ab["cointegrated"]
    # spread = A - h*B stationary requires h = 1/1.5 ~ 0.667
    assert abs(scan_ab["hedge_ratio"] - 1 / 1.5) < 0.05
    assert scan_ab["half_life_bars"] < 50          # fast enough to trade
    impostors = scan[scan[["leg_x", "leg_y"]].isin(["C"]).any(axis=1)]
    assert not impostors["cointegrated"].any()     # no false admits
    print(f"[johansen]  scan:\n{scan.round(3).to_string(index=False)}")

    # ---- Kalman: tracks a DRIFTING beta a rolling OLS would lag ----------
    n = 3000
    x_lvl = 4.6 + np.cumsum(rng.normal(0, 0.01, n))
    beta_true = np.linspace(1.0, 2.0, n)           # relationship drifts 1 -> 2
    y_lvl = beta_true * x_lvl + 0.5 + rng.normal(0, 0.01, n)
    idx = pd.RangeIndex(n)
    kf = KalmanHedgeRatio(delta=1e-4, r=1e-4)
    kres = kf.filter(pd.Series(x_lvl, idx), pd.Series(y_lvl, idx))

    burn = 100                                      # diffuse-prior warm-up
    est, tru = kres["beta"].iloc[burn:], beta_true[burn:]
    corr = float(np.corrcoef(est, tru)[0, 1])
    assert corr > 0.95                              # tracks the drift...
    assert abs(est.iloc[-1] - 2.0) < 0.15           # ...and ends near truth
    assert np.isfinite(kres["z"].iloc[burn:]).all()
    print(f"[kalman]    beta path corr with truth: {corr:.3f}, "
          f"final beta {est.iloc[-1]:.3f} (true 2.0), "
          f"innovation z in [{kres['z'].iloc[burn:].min():.2f}, "
          f"{kres['z'].iloc[burn:].max():.2f}]")
    print("\n[verdict]   statarb stack: admission (Johansen) -> timescale (OU) "
          "-> live hedge (Kalman) all verified")


if __name__ == "__main__":
    test_modules_1_2()
    test_cpcv_no_leakage()
    test_cpcv_backtest_and_dsr()
    test_kelly_sizing_units()
    test_alpha_engine_cpcv_dsr()
    test_statarb_module()
    print("\nALL TESTS PASSED")
