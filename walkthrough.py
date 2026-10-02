"""
QUANTSYS WALKTHROUGH — run the whole engine one stage at a time.

This is a teaching script. It does exactly what tests/test_smoke.py does,
but stops at every stage to show you what went IN and what came OUT, so you
can see the shape of the data as it moves through the pipeline.

It needs NO internet and NO paid data: stage 1 generates its own tick tape.

Run it:      py walkthrough.py
Run one stage: py walkthrough.py 3        (runs stages 1..3 only)

The pipeline:

  1 ticks -> 2 bars -> 3 features -> 4 volatility -> 5 events -> 6 labels
    -> 7 feature matrix -> 8 cross-validation -> 9 model+sizing -> 10 verdict
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- presentation
STAGE = 0


def stage(title: str) -> None:
    global STAGE
    STAGE += 1
    print(f"\n{'=' * 78}\n STAGE {STAGE}: {title}\n{'=' * 78}")


def note(text: str) -> None:
    for line in text.strip().split("\n"):
        print(f"   | {line.strip()}")
    print()


MAX_STAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 99
SEED = 42


# ============================================================================ #
stage("TICKS — where the data comes from")
# ============================================================================ #
from quantsys.data import generate_ticks

note("""
    generate_ticks() simulates a raw trade tape: one row per trade, with a
    price and a size, on an irregular timestamp index.

    It is deliberately ALPHA-FREE. The price is a martingale, so no model can
    genuinely predict it. That is the point: it is a control. If the pipeline
    ever reports that it found skill here, the pipeline has a leak.

    To go live you replace this ONE call with from_databento_trades() or
    from_polygon_trades(). Everything downstream is unchanged.
""")

ticks = generate_ticks(n_ticks=100_000, seed=SEED)
print(ticks.head(3))
print(f"\n   {len(ticks):,} ticks over {len(np.unique(ticks.index.date))} sessions, "
      f"price {ticks['price'].min():.2f}-{ticks['price'].max():.2f}")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("BARS — compressing ticks into observations")
# ============================================================================ #
from quantsys.data import dollar_bars

note("""
    We do NOT use 5-minute bars. Time bars oversample quiet periods and
    undersample busy ones. Instead we cut a new bar every time a fixed amount
    of DOLLAR VOLUME has traded, so each bar carries similar information.

    The threshold sets bar density. Rule of thumb: average daily dollar volume
    divided by the number of bars per day you want.

    Note the index name: bar_close_ts. Each bar is stamped at the time of its
    LAST tick, because that is the first moment the bar is fully observable.
""")

n_days = len(np.unique(ticks.index.date))
adv = (ticks["price"] * ticks["size"]).sum() / n_days
bars = dollar_bars(ticks, dollars_per_bar=adv / 100)   # aim for ~100 bars/day

close = bars["close"]
log_px = np.log(close)
print(bars.head(3).to_string())
print(f"\n   {len(bars):,} bars from {len(ticks):,} ticks "
      f"(~{len(bars) / n_days:.0f} bars/day)")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("FEATURES — stationary, but with memory")
# ============================================================================ #
from quantsys.features import frac_diff_ffd, find_min_ffd_order

note("""
    Prices are non-stationary: a model trained on them learns price LEVELS,
    which never recur. The usual fix is returns (differencing once), but that
    erases nearly all memory in the series.

    Fractional differentiation differences by a REAL number d instead of 1.
    We search for the smallest d that still passes a stationarity test, which
    is the point of maximum retained memory.

    LEAKAGE RULE: fit d* on training data only, then freeze it. Re-fitting d
    on data that includes your test period leaks.
""")

d_star, diag = find_min_ffd_order(log_px, threshold=1e-4)
print(diag.head(8).round(4).to_string())
print(f"\n   d* = {d_star}  ->  correlation with original price: "
      f"{diag.loc[d_star, 'corr_with_original']:.3f}")
note(f"""
    Read that: differencing by only {d_star} made the series stationary while
    keeping {diag.loc[d_star, 'corr_with_original']:.0%} of the original price
    signal. Full differencing (d=1, plain returns) would keep almost none.
""")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("VOLATILITY — the unit that scales everything")
# ============================================================================ #
from quantsys.labeling import ewma_volatility

note("""
    Almost nothing downstream is expressed in percent. Barriers, event
    thresholds and holding periods are all expressed in units of CURRENT
    volatility, so that "a 1-sigma profit target" means the same thing in a
    calm month as in a violent one.

    This estimator is strictly point-in-time: the value at time t uses only
    data before t.
""")

vol = ewma_volatility(close, span=50, horizon=pd.Timedelta(days=1))
print(vol.dropna().describe().round(5).to_string())
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("EVENTS — deciding WHEN to make a prediction")
# ============================================================================ #
from quantsys.labeling import cusum_filter

note("""
    We do not predict on every bar. Consecutive bars produce almost identical,
    heavily overlapping labels and waste the model on periods where nothing
    happened.

    The CUSUM filter accumulates price drift and fires only when it exceeds a
    threshold, then resets. The threshold is a multiple of volatility, so
    event density stays stable across regimes.

    Lower the 0.75 multiplier to get more events, raise it to get fewer.
""")

t_events = cusum_filter(close, threshold=vol * 0.75)
print(f"   {len(bars):,} bars  ->  {len(t_events)} events "
      f"({len(t_events) / len(bars):.1%} of bars sampled)")
print(f"   first 3 event times: {list(t_events[:3])}")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("LABELS — the triple barrier")
# ============================================================================ #
from quantsys.labeling import add_vertical_barrier, get_events, get_bins

note("""
    For each event we set three barriers and see which is touched FIRST:
      upper  = profit target      -> label +1
      lower  = stop loss          -> label -1
      vertical = time expiry      -> label  0

    This is the whole reason not to use "return over the next N bars": that
    ignores the path. A trade that fell 8% before closing +1% is not the same
    as one that went straight up. Triple barriers label what a real position
    with a real stop would actually have experienced.

    The output column t1 is the moment the barrier was touched. Remember that
    column, stage 7 depends on it entirely.
""")

t1_vert = add_vertical_barrier(t_events, close, pd.Timedelta(days=2))
events = get_events(close, t_events, pt_sl=(1.0, 1.0), trgt=vol,
                    min_ret=1e-5, t1=t1_vert)
labels = get_bins(events, close)

print(labels.head(5).round(5).to_string())
print(f"\n   which barrier was hit first: {events['touch'].value_counts().to_dict()}")
print(f"   label balance:                {labels['bin'].value_counts().to_dict()}")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("FEATURE MATRIX — line features up with labels")
# ============================================================================ #
note("""
    Every feature must be observable AT the event time. We build a frame of
    features indexed like the bars, then reindex it onto the event times and
    drop rows with any NaN (mostly the warm-up window of the FFD filter).

    X and the labels now share one index: the event start time t0.
""")

feats = pd.DataFrame({
    "ffd": frac_diff_ffd(log_px, d=0.35, threshold=1e-4),
    "vol": vol,
    "mom5": close.pct_change(5),
    "vwap_dev": close / bars["vwap"] - 1.0,
})
X = feats.reindex(labels.index)
ok = X.notna().all(axis=1)
X = X[ok]
y = labels.loc[ok, "bin"]
ret = labels.loc[ok, "ret"]
t1 = labels.loc[ok, "t1"]

print(X.head(3).round(5).to_string())
print(f"\n   X: {X.shape[0]} events x {X.shape[1]} features")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("CROSS-VALIDATION — the part that stops you fooling yourself")
# ============================================================================ #
from quantsys.backtest import CombinatorialPurgedCV

note("""
    Ordinary k-fold is INVALID here. A label formed at t0 depends on the price
    path all the way to t1, so a training sample whose window overlaps a test
    sample has already seen part of the answer.

    Two fixes, both automatic:
      PURGE   drop training samples whose [t0,t1] overlaps the test block
      EMBARGO drop a further slice of samples right after the test block

    Splitting into N groups and testing k at a time also gives you MANY
    backtest paths instead of one, so you get a DISTRIBUTION of Sharpe ratios
    rather than a single lucky number.

    Note it only ever receives t1. It never sees your features or your labels,
    because leakage is a property of the label geometry, not the model.
""")

cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_pct=0.02)
print(f"   {cv.get_n_splits()} splits, reassembled into {cv.n_paths} full backtest paths")
for i, (tr, te, combo) in enumerate(cv.split(t1)):
    if i < 3:
        print(f"     split {i}: train={len(tr):>4}  test={len(te):>4}  "
              f"purged+embargoed={len(t1) - len(tr) - len(te):>3}  test groups={combo}")
print("     ...")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("THE ENGINE — direction, then conviction, then size")
# ============================================================================ #
from quantsys.models import AlphaEngine
from quantsys.backtest import sharpe_ratio

note("""
    Two models, deliberately separated:
      PRIMARY (XGBoost)  predicts DIRECTION, side = -1 or +1
      META    (RandomForest) predicts P(the primary is right about this one)

    Then Kelly turns that probability into a position SIZE, with a veto: below
    the confidence floor the size is exactly zero. A low-conviction trade is
    not a small trade, it is no trade.

    Inside fit(), the engine runs its OWN purged K-fold on the training data
    so the meta-model only ever sees the primary's out-of-sample behaviour.
    Skip that and the meta-model learns to trust a primary that looks far
    better than it will ever be live, and Kelly then over-bets.
""")

split_sharpes, path_chunks, veto_rates = [], {}, []
groups = cv.get_groups(len(ret))
pa = cv.path_assignments().set_index(["split", "group"])["path"]

for split_no, (tr, te, combo) in enumerate(cv.split(t1)):
    engine = AlphaEngine(random_state=SEED).fit(X.iloc[tr], ret.iloc[tr], t1.iloc[tr])
    out = engine.predict(X.iloc[te])
    pnl = out["position"].to_numpy() * ret.iloc[te].to_numpy()
    split_sharpes.append(sharpe_ratio(pnl))
    veto_rates.append(float((out["size"] == 0).mean()))

    offset = 0
    for g in combo:
        m = len(groups[g])
        path_chunks[(pa.loc[(split_no, g)], g)] = pnl[offset:offset + m]
        offset += m

    if split_no == 0:
        print("   what predict() gives you, one row per event:\n")
        print(out.head(5).round(4).to_string())

print(f"\n   averaged over all {len(veto_rates)} splits, "
      f"{np.mean(veto_rates):.0%} of signals were vetoed (size forced to 0)")
print(f"   veto rate ranges from {min(veto_rates):.0%} to {max(veto_rates):.0%} "
      f"across splits — conviction genuinely varies by regime")
if STAGE >= MAX_STAGE:
    sys.exit()


# ============================================================================ #
stage("VERDICT — paying the multiple-testing bill")
# ============================================================================ #
from quantsys.backtest import probabilistic_sharpe_ratio, deflated_sharpe_ratio

note("""
    Reassemble the out-of-sample chunks into complete backtest paths, then ask
    the only question that matters: is this real?

    PSR adjusts the Sharpe for sample length, skew and fat tails.
    DSR additionally charges you for how many configurations you TRIED. Run
    enough backtests and the best one always looks good by luck alone.
""")

path_returns = [
    np.concatenate([path_chunks[(p, g)] for g in range(6)])
    for p in range(cv.n_paths)
]
path_srs = np.array([sharpe_ratio(r) for r in path_returns])
best = int(np.argmax(path_srs))
psr = probabilistic_sharpe_ratio(path_returns[best], 0.0)
dsr, sr0 = deflated_sharpe_ratio(path_returns[best], split_sharpes)

print(f"   Sharpe of each of the {cv.n_paths} paths: {np.round(path_srs, 4).tolist()}")
print(f"   best path Sharpe               : {path_srs[best]:.4f}")
print(f"   PSR (naive, ignores selection) : {psr:.3f}   <- looks encouraging")
print(f"   hurdle SR0 for {len(split_sharpes)} trials      : {sr0:.4f}")
print(f"   DSR (after paying for search)  : {dsr:.3f}   <- the honest number")

note(f"""
    DSR = {dsr:.3f} is the CORRECT answer. This data has no alpha in it by
    construction, so the only acceptable verdict is "no skill".

    Notice PSR said {psr:.2f} on the same returns. That gap is exactly the
    trap this whole architecture exists to close. When you run real data,
    DSR is the number you believe. Anything under 0.95 is not a discovery.
""")

print("=" * 78)
print(" Walkthrough complete. Now open the file and change something:")
print("   - stage 2: bars/day (adv/100)       -> more or fewer observations")
print("   - stage 5: CUSUM multiplier (0.75)  -> more or fewer trades")
print("   - stage 6: pt_sl=(1.0, 1.0)         -> try (2.0, 1.0), asymmetric")
print("   - stage 9: AlphaEngine(prob_floor=) -> how selective the veto is")
print(" Every one of those is a 'trial'. Count them, and feed the count to DSR.")
print("=" * 78)
