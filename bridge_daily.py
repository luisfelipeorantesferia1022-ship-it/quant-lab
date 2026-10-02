"""
THE BRIDGE — run watchlist.txt through the quantsys engine on free daily data.

This is the missing wire between your two programs. The screener produces
candidate tickers; this feeds them into the labeling / validation pipeline and
asks the only question that matters:

    "Does 'buy oversold high-vol names' survive honest validation?"

Costs nothing. Uses yfinance daily bars, not tick data.

    py bridge_daily.py                 # uses watchlist.txt
    py bridge_daily.py SPY AAPL MSFT   # or pass tickers directly

WHAT IS DIFFERENT FROM walkthrough.py
-------------------------------------
walkthrough.py runs ONE synthetic instrument sampled into ~2,100 dollar bars.
Here we have ~500 DAILY bars per name, which changes three things:

  1. No dollar bars. Daily OHLC has no tick tape to sample from, so the daily
     close IS the bar. This is a real downgrade -- you lose activity-based
     sampling -- but everything downstream works unchanged.

  2. FFD threshold must be 1e-3, not 1e-4. At 1e-4 the filter needs 332 bars
     of warm-up, which would eat most of a 2-year daily series.

  3. Events must be POOLED across tickers to get a usable sample. One name
     yields maybe 15 events; that is far too few to validate anything.

THE POOLING CAVEAT — read this before believing any number below
----------------------------------------------------------------
Pooling correlated names inflates your apparent sample size. Eight utilities
selling off on the same rate headline produce eight events that look
independent to the model but are really one observation.

Purging helps: CPCV drops training samples whose label window overlaps the
test window, and contemporaneous events across tickers overlap by definition.
But purging cannot manufacture information that is not there. Treat the event
count as an upper bound on your true sample size, not the real thing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from quantsys.backtest import (
    CombinatorialPurgedCV,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)
from quantsys.features import frac_diff_ffd
from quantsys.labeling import add_vertical_barrier, cusum_filter, ewma_volatility, get_bins, get_events
from quantsys.models import AlphaEngine

# ------------------------------------------------------------------ knobs
# Every one of these is a "trial". Change one, and the DSR hurdle rises.
HISTORY = "2y"                      # daily bars per name
FFD_D = 0.35                        # differencing order
FFD_THRESHOLD = 1e-3                # -> ~61 bar warm-up (see module docstring)
VOL_SPAN = 50
VOL_HORIZON = pd.Timedelta(days=5)  # estimate vol of a 5-day move
CUSUM_MULT = 0.5                    # lower than walkthrough: daily bars are scarcer
MAX_HOLD = pd.Timedelta(days=14)    # ~10 trading days
PT_SL = (1.0, 1.0)                  # symmetric barriers
N_GROUPS, K_TEST, EMBARGO = 6, 2, 0.02
SEED = 42


def load_tickers() -> list[str]:
    if len(sys.argv) > 1:
        return [t.upper() for t in sys.argv[1:]]
    wl = Path(__file__).with_name("watchlist.txt")
    if not wl.exists():
        raise SystemExit("watchlist.txt not found — run tier1_screener.py first.")
    return [t.strip() for t in wl.read_text().split("\n") if t.strip()]


def build_events_for(ticker: str, close: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Run one ticker through vol -> CUSUM -> triple barrier -> features."""
    close = close.dropna()
    if len(close) < 200:
        return None

    log_px = np.log(close)
    vol = ewma_volatility(close, span=VOL_SPAN, horizon=VOL_HORIZON)

    t_events = cusum_filter(close, threshold=vol * CUSUM_MULT)
    if len(t_events) < 5:
        return None

    t1_vert = add_vertical_barrier(t_events, close, MAX_HOLD)
    events = get_events(close, t_events, pt_sl=PT_SL, trgt=vol, min_ret=1e-4, t1=t1_vert)
    if events.empty:
        return None
    labels = get_bins(events, close)

    feats = pd.DataFrame({
        "ffd": frac_diff_ffd(log_px, d=FFD_D, threshold=FFD_THRESHOLD),
        "vol": vol,
        "mom5": close.pct_change(5),
        "mom20": close.pct_change(20),
        # distance from the 20d mean — the screener's own mean-reversion idea,
        # handed to the model as a feature rather than assumed to work.
        "dev20": close / close.rolling(20).mean() - 1.0,
    })
    X = feats.reindex(labels.index)
    ok = X.notna().all(axis=1)
    if ok.sum() == 0:
        return None

    X = X[ok].copy()
    X["ticker"] = ticker
    return X, labels.loc[ok]


def main() -> None:
    tickers = load_tickers()
    print(f"[1/5] Downloading {HISTORY} of daily bars for {len(tickers)} names ...")
    raw = yf.download(tickers, period=HISTORY, interval="1d", auto_adjust=True,
                      group_by="column", threads=True, progress=False)
    closes = raw["Close"].sort_index()
    if isinstance(closes, pd.Series):                      # single-ticker case
        closes = closes.to_frame(tickers[0])
    print(f"      {closes.shape[0]} sessions x {closes.shape[1]} tickers "
          f"({closes.index[0].date()} -> {closes.index[-1].date()})")

    # ---------------------------------------------------------------- events
    print("[2/5] Labeling each name (vol -> CUSUM -> triple barrier) ...")
    X_parts, L_parts, per_ticker = [], [], {}
    for t in closes.columns:
        built = build_events_for(t, closes[t])
        if built is None:
            continue
        Xi, Li = built
        X_parts.append(Xi)
        L_parts.append(Li)
        per_ticker[t] = len(Xi)

    if not X_parts:
        raise SystemExit("No ticker produced usable events. Try a longer HISTORY.")

    X = pd.concat(X_parts).sort_index()
    L = pd.concat(L_parts).sort_index()
    tickers_col = X.pop("ticker")

    print(f"      events per ticker: {per_ticker}")
    print(f"      pooled: {len(X)} events across {len(per_ticker)} names")

    # ---------------------------------------------------------------- overlap
    ret, t1 = L["ret"], L["t1"]
    print("[3/5] Checking how much of that sample is genuinely independent ...")
    t0i = pd.DatetimeIndex(X.index).asi8
    t1i = pd.DatetimeIndex(t1).asi8
    order = np.argsort(t0i, kind="stable")
    t0i, t1i = t0i[order], t1i[order]
    X, ret, t1 = X.iloc[order], ret.iloc[order], t1.iloc[order]
    tickers_col = tickers_col.iloc[order]

    # average number of OTHER labels live at the same time as each label
    live = sum(((t0i <= t1i[i]) & (t1i >= t0i[i])).sum() - 1 for i in range(len(t0i))) / len(t0i)
    print(f"      each label overlaps {live:.1f} others on average")
    print(f"      -> rough independent-sample indicator: ~{len(X) / (1 + live):.0f}, not {len(X)}")
    print("      (a crude heuristic, NOT a formal effective sample size — but the")
    print("       order of magnitude is the point. Raise CUSUM_MULT or shorten")
    print("       MAX_HOLD to reduce overlap.)")

    if len(X) < 60:
        print("\n   STOPPING: too few events to validate anything honestly.")
        print("   Increase HISTORY, lower CUSUM_MULT, or add more tickers.")
        return

    # ---------------------------------------------------------------- CPCV
    print(f"[4/5] Running the engine under CPCV ({N_GROUPS} groups, {K_TEST} test) ...")
    cv = CombinatorialPurgedCV(N_GROUPS, K_TEST, embargo_pct=EMBARGO)
    groups = cv.get_groups(len(ret))
    pa = cv.path_assignments().set_index(["split", "group"])["path"]

    path_chunks, split_sharpes, veto_rates = {}, [], []
    for split_no, (tr, te, combo) in enumerate(cv.split(t1)):
        try:
            engine = AlphaEngine(random_state=SEED).fit(X.iloc[tr], ret.iloc[tr], t1.iloc[tr])
            out = engine.predict(X.iloc[te])
            pnl = out["position"].to_numpy() * ret.iloc[te].to_numpy()
            veto_rates.append(float((out["size"] == 0).mean()))
        except ValueError as exc:
            print(f"      split {split_no} skipped: {exc}")
            pnl = np.zeros(len(te))
            veto_rates.append(1.0)

        split_sharpes.append(sharpe_ratio(pnl))
        offset = 0
        for g in combo:
            m = len(groups[g])
            path_chunks[(pa.loc[(split_no, g)], g)] = pnl[offset:offset + m]
            offset += m

    path_returns = [
        np.concatenate([path_chunks[(p, g)] for g in range(N_GROUPS)])
        for p in range(cv.n_paths)
    ]
    path_srs = np.array([sharpe_ratio(r) for r in path_returns])
    best = int(np.argmax(path_srs))
    psr = probabilistic_sharpe_ratio(path_returns[best], 0.0)
    dsr, sr0 = deflated_sharpe_ratio(path_returns[best], split_sharpes)

    # ---------------------------------------------------------------- verdict
    print("[5/5] Verdict\n")
    print("=" * 78)
    print(f"   pooled events              : {len(X)}")
    print(f"   independent-ish (indicator) : ~{len(X) / (1 + live):.0f}")
    print(f"   base rate of winners       : {(ret > 0).mean():.1%}")
    print(f"   avg veto rate              : {np.mean(veto_rates):.0%}")
    print(f"   per-path Sharpe            : {np.round(path_srs, 4).tolist()}")
    print(f"   best path Sharpe           : {path_srs[best]:.4f}")
    print(f"   PSR  (ignores selection)   : {psr:.3f}")
    print(f"   DSR  (hurdle SR0={sr0:.3f})   : {dsr:.3f}   <- the honest number")
    print("=" * 78)

    if dsr >= 0.95:
        print("\n   DSR >= 0.95. Before believing this, check: did you re-run with")
        print("   different knobs? Every variant you tried is a trial and belongs")
        print("   in the DSR trial count. Also re-read the pooling caveat above —")
        print("   correlated names inflate the sample and flatter the result.")
    else:
        print("\n   DSR < 0.95 — no statistically significant skill detected.")
        print("   That is the expected and honest outcome here, and it is not a")
        print("   failure. You have measured an idea instead of assuming it.")
        print("   Note how much higher PSR looked. That gap is the whole point.")

    out_csv = Path(__file__).with_name("bridge_events.csv")
    pd.DataFrame({
        "ticker": tickers_col, "ret": ret, "t1": t1, "bin": L["bin"].iloc[order],
    }).to_csv(out_csv)
    print(f"\n   Event-level detail written to {out_csv.name}")


if __name__ == "__main__":
    main()
