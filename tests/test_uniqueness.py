"""
Tests for label uniqueness and sample weighting (AFML Ch. 4).

Every case here is hand-computable. Uniqueness is the number that decides
whether a backtest result is significant, so it is verified against closed-form
answers rather than against its own past output.

Run:  py -m pytest tests/test_uniqueness.py -q   (or: py tests\\test_uniqueness.py)
"""

import sys
import pathlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from quantsys.labeling.uniqueness import (          # noqa: E402
    average_uniqueness,
    effective_sample_size,
    num_concurrent_events,
    sample_weights,
    time_decay_weights,
)

T = pd.Timestamp
BARS = pd.DatetimeIndex(pd.date_range("2024-01-01", "2024-01-10", freq="D"))


def _labels(pairs):
    return pd.Series([T(b) for _, b in pairs], index=pd.DatetimeIndex([T(a) for a, _ in pairs]))


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #


def test_disjoint_labels_are_fully_unique():
    """Labels that never overlap are worth a full observation each."""
    t1 = _labels([("2024-01-01", "2024-01-02"),
                  ("2024-01-03", "2024-01-04"),
                  ("2024-01-05", "2024-01-06")])
    u = average_uniqueness(t1, BARS)
    assert np.allclose(u.to_numpy(), 1.0)
    assert np.isclose(effective_sample_size(t1, BARS), 3.0)
    print("[disjoint]   u = 1.0 each, ESS = 3 of 3 labels")


def test_identical_labels_collapse_to_one_observation():
    """k perfectly stacked labels carry the information of exactly one."""
    for k in (2, 3, 5):
        t1 = pd.Series([T("2024-01-05")] * k,
                       index=pd.DatetimeIndex([T("2024-01-01")] * k))
        u = average_uniqueness(t1, BARS)
        assert np.allclose(u.to_numpy(), 1.0 / k)
        assert np.isclose(effective_sample_size(t1, BARS), 1.0)
    print("[stacked]    k identical labels -> u = 1/k, ESS = 1 for k in {2,3,5}")


def test_partial_overlap_is_hand_checkable():
    """Two labels sharing exactly half their span.

    A spans 01-01..01-04, B spans 01-03..01-06.
    Concurrency over 01-01..01-06 is [1, 1, 2, 2, 1, 1].
    A's uniqueness = mean(1, 1, 1/2, 1/2) = 0.75. Same for B.
    """
    t1 = _labels([("2024-01-01", "2024-01-04"), ("2024-01-03", "2024-01-06")])
    conc = num_concurrent_events(t1, BARS[:6])
    assert conc.tolist() == [1, 1, 2, 2, 1, 1]
    u = average_uniqueness(t1, BARS)
    assert np.allclose(u.to_numpy(), 0.75)
    assert np.isclose(effective_sample_size(t1, BARS), 1.5)
    print("[partial]    concurrency [1,1,2,2,1,1] -> u = 0.75, ESS = 1.5")


def test_uniqueness_is_bounded():
    """u must live in (0, 1] whatever the geometry."""
    rng = np.random.default_rng(0)
    bars = pd.bdate_range("2024-01-01", periods=200)
    starts = np.sort(rng.choice(np.arange(150), 80, replace=False))
    t1 = pd.Series([bars[min(s + rng.integers(1, 30), 199)] for s in starts],
                   index=pd.DatetimeIndex([bars[s] for s in starts]))
    u = average_uniqueness(t1, bars)
    assert (u > 0).all() and (u <= 1.0 + 1e-12).all()
    assert effective_sample_size(t1, bars) <= len(t1) + 1e-9
    print(f"[bounded]    80 random labels -> u in [{u.min():.3f}, {u.max():.3f}], "
          f"ESS {effective_sample_size(t1, bars):.1f} <= 80")


def test_ess_falls_as_overlap_rises():
    """More overlap must mean strictly less effective evidence."""
    bars = pd.bdate_range("2024-01-01", periods=300)
    starts = np.arange(0, 200, 5)
    prev = None
    for hold in (1, 5, 20, 60):
        t1 = pd.Series([bars[min(s + hold, 299)] for s in starts],
                       index=pd.DatetimeIndex([bars[s] for s in starts]))
        ess = effective_sample_size(t1, bars)
        if prev is not None:
            assert ess < prev, "longer holds must reduce ESS"
        prev = ess
        print(f"[monotone]   hold={hold:>2} bars -> ESS = {ess:6.1f} of {len(starts)} labels")


# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #


def test_time_decay_is_monotone_and_hits_its_target():
    bars = pd.bdate_range("2024-01-01", periods=60)
    t1 = pd.Series([bars[min(i + 2, 59)] for i in range(50)],
                   index=pd.DatetimeIndex(bars[:50]))
    u = average_uniqueness(t1, bars)
    for last in (1.0, 0.5, 0.0):
        w = time_decay_weights(u, last)
        assert np.all(np.diff(w.to_numpy()) >= -1e-12), "decay must not increase backwards"
        assert w.iloc[-1] >= w.iloc[0]
        assert (w >= 0).all()
    assert np.allclose(time_decay_weights(u, 1.0).to_numpy(), 1.0)
    print("[decay]      monotone for last_weight in {1.0, 0.5, 0.0}; 1.0 disables")


def test_sample_weights_are_clean():
    bars = pd.bdate_range("2024-01-01", periods=120)
    starts = np.arange(0, 100, 2)
    t1 = pd.Series([bars[min(s + 8, 119)] for s in starts],
                   index=pd.DatetimeIndex([bars[s] for s in starts]))
    ret = pd.Series(np.random.default_rng(1).normal(0, 0.02, len(t1)), index=t1.index)

    w = sample_weights(t1, ret)
    assert np.isclose(w.mean(), 1.0), "normalized weights must average 1"
    assert (w >= 0).all() and np.isfinite(w).all() and not w.isna().any()

    # Degenerate returns must not produce all-zero weights.
    w0 = sample_weights(t1, pd.Series(0.0, index=t1.index))
    assert np.isclose(w0.mean(), 1.0) and (w0 > 0).all()
    print("[weights]    normalized to mean 1, finite, non-negative; "
          "zero-return fold falls back to uniqueness")


def test_weighted_engine_matches_unweighted_when_labels_are_disjoint():
    """With no overlap every weight is equal, so weighting must be a no-op
    on the label geometry (ESS == label count)."""
    bars = pd.bdate_range("2024-01-01", periods=300)
    starts = np.arange(0, 290, 10)
    t1 = pd.Series([bars[s + 5] for s in starts],
                   index=pd.DatetimeIndex([bars[s] for s in starts]))
    u = average_uniqueness(t1, bars)
    assert np.allclose(u.to_numpy(), 1.0)
    assert np.isclose(effective_sample_size(t1, bars), len(t1))
    w = sample_weights(t1, None)
    assert np.allclose(w.to_numpy(), 1.0)
    print(f"[no-op]      disjoint labels -> all weights 1.0, ESS = {len(t1)} = n")


if __name__ == "__main__":
    test_disjoint_labels_are_fully_unique()
    test_identical_labels_collapse_to_one_observation()
    test_partial_overlap_is_hand_checkable()
    test_uniqueness_is_bounded()
    test_ess_falls_as_overlap_rises()
    test_time_decay_is_monotone_and_hits_its_target()
    test_sample_weights_are_clean()
    test_weighted_engine_matches_unweighted_when_labels_are_disjoint()
    print("\nALL UNIQUENESS TESTS PASSED")
