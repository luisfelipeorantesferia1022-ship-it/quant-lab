"""
H3: ETF direction with the full ML engine. PREREGISTRATION.md, H3.

    py hypotheses\\h3_etf_ml.py H3.a [--dry-run]

The engine as originally designed: CUSUM events, symmetric triple barriers,
fractionally differentiated features, XGBoost primary for direction, a
calibrated meta-model for conviction, Kelly sizing with a veto, all inside
CPCV (WeightedAlphaEngine, uniqueness-weighted). The only change from the
walkthrough is the data: 25 liquid ETFs, daily, instead of synthetic ticks.

Signal day d = the CUSUM event bar; position opened at the close of d+1.
Basket = equal-weight return of the ETFs that had a price at entry.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import (ETF25, assemble, in_window, make_context, next_session,
                    registered_params, run_and_report, split_for_holdout)
from quantsys.features import frac_diff_ffd
from quantsys.labeling import cusum_filter, ewma_volatility
from quantsys.models import WeightedAlphaEngine
from quantsys.research.events import label_events


def build(store, p: dict):
    ohlcv = store.ohlcv(ETF25)
    close = pd.DataFrame({t: d["Close"] for t, d in ohlcv.items()}).sort_index()
    basket_mom20 = close.pct_change(20, fill_method=None).mean(axis=1)
    parts = []
    for tk, df in ohlcv.items():
        c = df["Close"]
        vol = ewma_volatility(c, span=p["vol_span"], horizon=pd.Timedelta(days=p["vol_horizon_days"]))
        days = cusum_filter(c, threshold=vol * p["cusum_mult"])
        t0 = next_session(c.index, days)
        sig_day = days[: len(t0)]
        keep = in_window(t0, store)
        t0, sig_day = t0[keep], sig_day[keep]
        if len(t0) == 0:
            continue
        lab = label_events(c, t0, vol, tuple(p["pt_sl"]), pd.Timedelta(days=p["max_hold_days"]))
        if lab.empty:
            continue
        sd = pd.Series(sig_day, index=t0).reindex(lab.index).to_numpy()
        f = pd.DataFrame({
            "ffd": frac_diff_ffd(np.log(c), d=p["ffd_d"], threshold=p["ffd_threshold"]),
            "vol": vol,
            "mom5": c.pct_change(5, fill_method=None),
            "mom20": c.pct_change(20, fill_method=None),
            "mom60": c.pct_change(60, fill_method=None),
            "dev20": c / c.rolling(20).mean() - 1.0,
        })
        f["rel_mom20"] = f["mom20"] - basket_mom20.reindex(c.index)
        X = f.reindex(sd)                         # features as of the signal day
        X.index = lab.index
        ok = X.notna().all(axis=1)
        parts.append(pd.DataFrame({"ret": lab["ret"], "t1": lab["t1"], "side": np.nan,
                                   "ticker": tk})[ok].join(X[ok]))
    ev = assemble(parts, close, None, ohlcv, p["features"], asset="etf")
    ev.side = None                                # the engine learns direction
    return ev


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["H3.a", "H3.b", "H3.c"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    p = registered_params(a.variant)
    ctx = make_context("holdout" if a.holdout else "research", a.dry_run)
    print(f"{a.variant}: building events ...")
    ev = build(ctx.store, p)
    print(f"   {len(ev)} events across {ev.group.nunique()} ETFs")
    eng = lambda: WeightedAlphaEngine(prob_floor=p["prob_floor"], random_state=42)   # noqa: E731
    train = None
    if a.holdout:
        train, ev = split_for_holdout(ev, ctx.store)
    return run_and_report(ctx, "H3", a.variant, p, ev, eng, train)


if __name__ == "__main__":
    main()
