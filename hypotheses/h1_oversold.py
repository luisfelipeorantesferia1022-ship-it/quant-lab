"""
H1: oversold bounce (the Tier 1 screener's idea). PREREGISTRATION.md, H1.

    py hypotheses\\h1_oversold.py H1.a            research run (logged trial)
    py hypotheses\\h1_oversold.py H1.a --dry-run  synthetic data, nothing logged

Signal on day d, for each liquid point-in-time member:
    SPY above its 20-day mean -> long  when RSI(14) first closes below 35
    SPY below its 20-day mean -> short when RSI(14) first closes above 65
Position opened at the close of d+1. Triple barrier at 1 x 5-day EWMA vol,
14-day expiry. H1.c keeps only names in the top quintile of 20-day realized
vol among eligible names on day d (the screener's ranking).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import (Panel, assemble, in_window, load_stock_panel, make_context, next_session,
                    realized_vol, registered_params, run_and_report, split_for_holdout,
                    wilder_rsi)
from quantsys.labeling import ewma_volatility
from quantsys.models.meta_engine import RuleMetaEngine
from quantsys.research.costs import half_spread_bps
from quantsys.research.events import label_events

FEATURES = ["rsi", "dev20", "rvol20", "mom5", "mom20", "spy_dev20", "dvol_rank", "half_spread"]


def signals(panel: Panel, spy: pd.Series, p: dict) -> pd.DataFrame:
    """date x ticker in {-1, 0, +1}: the rule's call on each signal day."""
    close = panel.close
    rsi = wilder_rsi(close, p["rsi_window"])
    prev = rsi.shift(1)
    spy = spy.reindex(close.index)
    bull = (spy > spy.rolling(20).mean()).to_numpy()[:, None]
    bear = (spy < spy.rolling(20).mean()).to_numpy()[:, None]
    long_ = (rsi < p["rsi_long"]) & (prev >= p["rsi_long"]) & bull
    short = (rsi > p["rsi_short"]) & (prev <= p["rsi_short"]) & bear
    sig = long_.astype(int) - short.astype(int)
    sig = sig.where(panel.eligible, 0)
    if p["vol_filter"] == "top_quintile_realized_vol_20d":
        rv = realized_vol(close).where(panel.eligible)
        pct = rv.rank(axis=1, pct=True)
        sig = sig.where(pct >= 0.8, 0)
    return sig


def build(panel: Panel, spy: pd.Series, p: dict, store) -> object:
    sig = signals(panel, spy, p)
    close = panel.close
    spy = spy.reindex(close.index)
    feats = {
        "rsi": wilder_rsi(close, p["rsi_window"]),
        "dev20": close / close.rolling(20).mean() - 1,
        "rvol20": realized_vol(close),
        "mom5": close.pct_change(5, fill_method=None),
        "mom20": close.pct_change(20, fill_method=None),
        "dvol_rank": (close * panel.volume).rolling(20).mean().where(panel.eligible)
                     .rank(axis=1, pct=True),
    }
    spy_dev = (spy / spy.rolling(20).mean() - 1)
    parts = []
    for tk in close.columns:
        s = sig[tk]
        days = s.index[s != 0]
        if len(days) == 0:
            continue
        c = close[tk].dropna()
        t0 = next_session(c.index, days)
        sig_day = days[: len(t0)]
        keep = in_window(t0, store)
        t0, sig_day = t0[keep], sig_day[keep]
        if len(t0) == 0:
            continue
        side = pd.Series(s.loc[sig_day].to_numpy(dtype=float), index=t0)
        vol = ewma_volatility(c, span=p["vol_span"], horizon=pd.Timedelta(days=p["vol_horizon_days"]))
        ended = p.get("data") == "sharadar" and c.index[-1] < close.index[-1]
        lab = label_events(c, t0, vol, tuple(p["pt_sl"]), pd.Timedelta(days=p["max_hold_days"]),
                           side=side, series_ended=ended)
        if lab.empty:
            continue
        sd = pd.Series(sig_day, index=t0).reindex(lab.index)
        f = pd.DataFrame({k: v[tk].reindex(sd.to_numpy()).to_numpy() for k, v in feats.items()},
                         index=lab.index)
        f["spy_dev20"] = spy_dev.reindex(sd.to_numpy()).to_numpy()
        f["half_spread"] = half_spread_bps(panel.ohlcv[tk]).reindex(lab.index).to_numpy()
        parts.append(pd.DataFrame({"ret": lab["ret"], "t1": lab["t1"],
                                   "side": side.reindex(lab.index), "ticker": tk}).join(f))
    ev = assemble(parts, close, panel.eligible, panel.ohlcv, FEATURES)
    if ev.X is not None:
        ev.X = ev.X.fillna(ev.X.median())
    return ev


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["H1.a", "H1.b", "H1.c", "H1.a.S", "H1.b.S", "H1.c.S"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    p = registered_params(a.variant)
    ctx = make_context("holdout" if a.holdout else "research", a.dry_run,
                       data=p.get("data", "yahoo"))
    print(f"{a.variant}: building events ...")
    panel = load_stock_panel(ctx.store, p["min_price"], p["min_dollar_vol_20d"])
    spy = ctx.store.load("SPY")["Close"]
    ev = build(panel, spy, p, ctx.store)
    print(f"   {len(ev)} events, long {int((ev.side > 0).sum())}, short {int((ev.side < 0).sum())}")
    eng = (lambda: RuleMetaEngine(prob_floor=p["prob_floor"], random_state=42)) \
        if p["mode"] == "meta" else None
    train = None
    if a.holdout:
        train, ev = split_for_holdout(ev, ctx.store)
    return run_and_report(ctx, "H1", a.variant, p, ev, eng, train)


if __name__ == "__main__":
    main()
