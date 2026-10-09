"""
H4: weekly short-term reversal. PREREGISTRATION.md, H4.

    py hypotheses\\h4_reversal.py H4.a [--dry-run]

On the last session of each calendar week, rank liquid point-in-time members
by their 5-session return. Long the bottom 10% (side +1), short the top 10%
(side -1). Enter at the next session's close, exit 5 sessions later at the
close. No profit or stop barrier: a fixed holding period, as registered.
H4.b ranks only names in the cheapest third by estimated half-spread.

A name that stops trading inside the hold exits at its last close, the same
rule the basket uses, so a delisting is a return, not a missing row.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import (Panel, assemble, in_window, load_stock_panel, make_context,
                    registered_params, run_and_report, split_for_holdout)
from quantsys.research.costs import half_spread_bps


def week_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.isocalendar().year, index.isocalendar().week]).max())


def build(panel: Panel, p: dict, store):
    close = panel.close
    idx = close.index
    lb, hold, q = p["lookback_sessions"], p["hold_sessions"], p["quantile"]
    past = close / close.shift(lb) - 1.0
    hs = None
    if p["spread_filter"] == "lowest_tercile_half_spread":
        hs = pd.DataFrame({t: half_spread_bps(d).reindex(idx) for t, d in panel.ohlcv.items()})

    filled = close.ffill()
    rows = []
    for d in week_ends(idx):
        i = idx.get_loc(d)
        if i + 1 + hold >= len(idx):
            continue
        t0, t1 = idx[i + 1], idx[i + 1 + hold]
        if not in_window(pd.DatetimeIndex([t0]), store)[0]:
            continue
        elig = panel.eligible.loc[d] & past.loc[d].notna() & close.loc[t0].notna()
        if hs is not None:
            h = hs.loc[d].where(elig)
            elig &= h <= h.quantile(1 / 3)
        r = past.loc[d][elig]
        if len(r) < 20:
            continue
        lo, hi = r.quantile(q), r.quantile(1 - q)
        picks = list(r[r <= lo].index.map(lambda t: (t, 1.0))) + \
            list(r[r >= hi].index.map(lambda t: (t, -1.0)))
        p0 = close.loc[t0]
        p1 = filled.loc[t1]                     # last close if it stopped trading
        for tk, side in picks:
            rows.append({"t0": t0, "ret": p1[tk] / p0[tk] - 1.0, "t1": t1,
                         "side": side, "ticker": tk})
    df = pd.DataFrame(rows).set_index("t0")
    return assemble([df], close, panel.eligible, panel.ohlcv)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["H4.a", "H4.b", "H4.a.S", "H4.b.S"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    p = registered_params(a.variant)
    ctx = make_context("holdout" if a.holdout else "research", a.dry_run,
                       data=p.get("data", "yahoo"))
    print(f"{a.variant}: building events ...")
    panel = load_stock_panel(ctx.store, p["min_price"], p["min_dollar_vol_20d"])
    ev = build(panel, p, ctx.store)
    print(f"   {len(ev)} position-weeks")
    train = None
    if a.holdout:
        train, ev = split_for_holdout(ev, ctx.store)
    return run_and_report(ctx, "H4", a.variant, p, ev, None, train)


if __name__ == "__main__":
    main()
