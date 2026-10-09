"""
H2: cointegrated pairs within sector. PREREGISTRATION.md, H2.

    py hypotheses\\h2_pairs.py H2.a [--dry-run]       (about 15 minutes on real data)

FORMATION (every January and July, first session of the month, F)
    Candidates: point-in-time members, liquid and fully priced over the 252
    sessions before F; the 200 with the highest 63-session dollar volume.
    Same-sector pairs only (sector rule: amendment A2). Johansen trace test at
    95% on log prices; keep pairs whose spread's OU half-life is 3 to 30
    sessions; the 20 with the largest trace statistic trade for six months.

TRADING (from F until the next formation; operational detail fixed in amendment A2)
    Hedge ratio beta_t from a Kalman filter on the pair's daily log RETURNS
    (delta as registered, observation noise = formation-window residual
    variance, started at the formation OLS beta). The spread S_t is the
    cumulative return of the hedged position, r_A - beta_{t-1} r_B. Its mean
    and stationary sd are the trailing 251-session mean and sd of S, through
    the previous day: z_t = (S_t - mean) / sd.
    Entry: |z| first reaches entry_z on day d, no open trade in that pair.
    Long the spread when z < 0 (long A, short beta B), short when z > 0.
    Opened at the close of d+1 with the hedge ratio known at d, held fixed.
    Exit: profit when the hedged position has gained |z_d| x sd (back to the
    mean), stop when it has lost the same, or after 3 half-lives (capped at
    60 calendar days), or when a leg stops trading.

P&L is per dollar of GROSS notional (1 + |beta|), so it is comparable to a
single-stock return. Cost: both legs' round trips, notional-weighted. The
position is market-neutral by construction, so the basket is 0 and no hedge
leg is charged.
"""

from __future__ import annotations

import argparse
import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd

from common import (Panel, in_window, load_stock_panel, make_context, registered_params,
                    run_and_report, split_for_holdout)
from quantsys.models.meta_engine import RuleMetaEngine
from quantsys.research import Events
from quantsys.research.costs import round_trip_cost
from quantsys.statarb import KalmanHedgeRatio, fit_ou_mle, johansen_test

warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning
                        if hasattr(np, "exceptions") else Warning)
FEATURES = ["absz", "half_life", "trace_ratio", "abs_beta", "sd_f", "days_in", "spy_rvol20"]


# --------------------------------------------------------------------------- #
# Sectors (amendment A2)
# --------------------------------------------------------------------------- #


def assign_sectors(names: list[str], known: pd.Series, rets: pd.DataFrame) -> dict[str, str]:
    """Current GICS sector where known. A name with no known sector (mostly
    names that LEFT the index, which Wikipedia's current table cannot label)
    is assigned the sector whose equal-weight index its formation-window
    returns correlate with most. Formation data only, so it is causal.
    Dropping those names instead would make the pair universe survivors-only."""
    out = {n: known[n] for n in names if n in known.index and isinstance(known[n], str)}
    groups = {}
    for n, s in out.items():
        groups.setdefault(s, []).append(n)
    idx = {s: rets[m].mean(axis=1) for s, m in groups.items() if len(m) >= 3}
    for n in names:
        if n in out or not idx:
            continue
        cors = {s: rets[n].corr(v) for s, v in idx.items()}
        out[n] = max(cors, key=lambda s: -1 if pd.isna(cors[s]) else cors[s])
    return out


# --------------------------------------------------------------------------- #
# Formation
# --------------------------------------------------------------------------- #


def formation_dates(index: pd.DatetimeIndex, months: list[int]) -> list[pd.Timestamp]:
    out = []
    for y in range(index[0].year, index[-1].year + 1):
        for m in months:
            pos = index.searchsorted(pd.Timestamp(y, m, 1))
            if pos < len(index):
                out.append(index[pos])
    return sorted(set(out))


def form_pairs(panel: Panel, sectors_known: pd.Series, F: pd.Timestamp, p: dict) -> list[dict]:
    close, idx = panel.close, panel.close.index
    i = idx.get_loc(F)
    n = p["formation_days"]
    if i < n:
        return []
    win = close.iloc[i - n:i]
    elig_prev = panel.eligible.iloc[i - 1]
    full = win.notna().all() & elig_prev
    cands = list(full[full].index)
    if len(cands) < 10:
        return []
    dv = (close * panel.volume).iloc[i - 63:i][cands].mean()
    cands = list(dv.sort_values(ascending=False).index[: p["liquidity_top_n"]])
    logp = np.log(win[cands])
    sec = assign_sectors(cands, sectors_known, logp.diff().dropna())
    by_sec = {}
    for nme in cands:
        by_sec.setdefault(sec.get(nme, "?"), []).append(nme)

    lo, hi = p["half_life_range"]
    found = []
    for s, members in by_sec.items():
        for a, b in combinations(sorted(members), 2):
            pair = logp[[a, b]]
            try:
                res = johansen_test(pair, significance=p["johansen_sig"])
            except Exception:                                      # noqa: BLE001
                continue
            if not res.trace_stats[0] > res.trace_crits[0]:
                continue
            h = -float(res.hedge_vector().iloc[1])
            spread = pair[a] - h * pair[b]
            try:
                ou = fit_ou_mle(spread, dt=1.0)
            except ValueError:
                continue
            if not (lo <= ou.half_life <= hi) or not np.isfinite(ou.stationary_std):
                continue
            found.append({"a": a, "b": b, "sector": s, "trace": float(res.trace_stats[0]),
                          "trace_ratio": float(res.trace_stats[0] / res.trace_crits[0]),
                          "half_life": ou.half_life, "sd_f": ou.stationary_std})
    found.sort(key=lambda r: -r["trace"])
    return found[: p["max_pairs"]]


# --------------------------------------------------------------------------- #
# Trading one pair through one window
# --------------------------------------------------------------------------- #


def trade_pair(panel: Panel, pr: dict, F: pd.Timestamp, F_next: pd.Timestamp | None,
               p: dict, spy_rvol: pd.Series, store) -> list[dict]:
    close, idx = panel.close, panel.close.index
    nf = p["formation_days"]
    i0 = idx.get_loc(F) - nf
    a, b = pr["a"], pr["b"]
    seg = np.log(close[[a, b]].iloc[i0:])
    seg = seg.loc[: seg[[a, b]].dropna().index.max()]
    seg = seg.dropna()
    if len(seg) < nf + 5:
        return []
    # Hedge ratio: Kalman on daily log RETURNS (amendment A2). In price levels
    # the beta and intercept states are nearly collinear and the filter absorbs
    # every deviation into its level within days, so no deviation ever builds.
    rets = seg.diff().dropna()
    form = rets.iloc[: nf - 1]
    ols_beta = float(np.polyfit(form[b], form[a], 1)[0])
    resid_var = float(np.var(form[a] - ols_beta * form[b], ddof=1))
    kf = KalmanHedgeRatio(delta=p["kalman_delta"], r=resid_var)
    kf.state[0] = ols_beta
    st = kf.filter(rets[b], rets[a])                # beta known at the close of t
    beta_prev = st["beta"].shift(1).fillna(ols_beta)
    hedged = rets[a] - beta_prev * rets[b]          # P&L of the hedged position
    S = hedged.cumsum()
    mu = S.rolling(nf - 1, min_periods=nf // 2).mean().shift(1)
    sdS = S.rolling(nf - 1, min_periods=nf // 2).std().shift(1)
    z = ((S - mu) / sdS).reindex(seg.index)
    st = st.reindex(seg.index).ffill().fillna({"beta": ols_beta})
    sd_series = sdS.reindex(seg.index)
    max_sessions = int(math.ceil(p["max_hold_halflives"] * pr["half_life"]))
    cap = pd.Timedelta(days=p["max_hold_cap_days"])
    days = seg.index
    out, busy_until = [], None
    trade_days = days[(days >= F) & ((days < F_next) if F_next is not None else True)]
    for d in trade_days:
        k = days.get_loc(d)
        if k + 1 >= len(days) or k == 0:
            continue
        if busy_until is not None and d <= busy_until:
            continue
        zd, zp = z.iloc[k], z.iloc[k - 1]
        if not (np.isfinite(zd) and np.isfinite(zp)):
            continue
        if not (abs(zd) >= p["entry_z"] > abs(zp)):
            continue
        t0 = days[k + 1]
        if not in_window(pd.DatetimeIndex([t0]), store)[0]:
            continue
        side = -1.0 if zd > 0 else 1.0
        b0 = float(st["beta"].iloc[k])
        ya, xb = seg[a].to_numpy(), seg[b].to_numpy()
        j0 = k + 1
        last = min(j0 + max_sessions, len(days) - 1)
        while last > j0 and days[last] - t0 > cap:
            last -= 1
        if last <= j0:
            continue
        path = side * ((ya[j0:last + 1] - ya[j0]) - b0 * (xb[j0:last + 1] - xb[j0]))
        sd = float(sd_series.iloc[k])
        dist = abs(zd) * sd
        hit = np.flatnonzero((path >= dist) | (path <= -dist))
        j1 = j0 + (int(hit[0]) if hit.size else last - j0)
        if j1 == j0:
            continue
        long_ret = ((ya[j1] - ya[j0]) - b0 * (xb[j1] - xb[j0])) / (1.0 + abs(b0))
        out.append({"t0": t0, "t1": days[j1], "ret": long_ret, "side": side,
                    "pair": f"{a}|{b}", "a": a, "b": b, "b0": b0,
                    "absz": abs(zd), "half_life": pr["half_life"], "trace_ratio": pr["trace_ratio"],
                    "abs_beta": abs(b0), "sd_f": sd, "days_in": (d - F).days,
                    "spy_rvol20": float(spy_rvol.reindex([d]).iloc[0])})
        busy_until = days[j1]
    return out


def build(panel: Panel, sectors_known: pd.Series, spy: pd.Series, p: dict, store):
    idx = panel.close.index
    Fs = formation_dates(idx, p["formation_months"])
    a, b = store.score_window() if store.phase == "research" else (store.research_start,
                                                                    store.holdout_end)
    Fs = [F for F in Fs if F <= b and F >= a - pd.Timedelta(days=200)]
    spy_rvol = np.log(spy).diff().rolling(20).std() * np.sqrt(252)
    rows = []
    for n, F in enumerate(Fs):
        pairs = form_pairs(panel, sectors_known, F, p)
        F_next = Fs[n + 1] if n + 1 < len(Fs) else None
        for pr in pairs:
            rows += trade_pair(panel, pr, F, F_next, p, spy_rvol, store)
        print(f"   formation {F.date()}: {len(pairs)} pairs, {len(rows)} trades so far")
    df = pd.DataFrame(rows).set_index("t0").sort_index(kind="stable")
    t0 = pd.DatetimeIndex(df.index)
    cost = np.empty(len(df))
    for i, r in enumerate(df.itertuples()):
        ca = round_trip_cost(panel.ohlcv[r.a], pd.DatetimeIndex([t0[i]]), hedged=False).iloc[0]
        cb = round_trip_cost(panel.ohlcv[r.b], pd.DatetimeIndex([t0[i]]), hedged=False).iloc[0]
        cost[i] = (ca + abs(r.b0) * cb) / (1.0 + abs(r.b0))
    return Events(ret=df["ret"], t1=df["t1"], bench=pd.Series(0.0, index=df.index),
                  cost=pd.Series(cost, index=df.index), group=df["pair"], side=df["side"],
                  X=df[FEATURES])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["H2.a", "H2.b", "H2.c", "H2.a.S", "H2.b.S", "H2.c.S"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    p = registered_params(a.variant)
    ctx = make_context("holdout" if a.holdout else "research", a.dry_run,
                       data=p.get("data", "yahoo"))
    print(f"{a.variant}: forming pairs and trading them ...")
    panel = load_stock_panel(ctx.store, 5, 20_000_000)
    spy = ctx.store.load("SPY")["Close"].reindex(panel.close.index)
    ev = build(panel, ctx.store.sectors(), spy, p, ctx.store)
    print(f"   {len(ev)} trades across {ev.group.nunique()} pairs")
    eng = (lambda: RuleMetaEngine(prob_floor=p["prob_floor"], random_state=42)) \
        if p["mode"] == "meta" else None
    train = None
    if a.holdout:
        train, ev = split_for_holdout(ev, ctx.store)
    return run_and_report(ctx, "H2", a.variant, p, ev, eng, train)


if __name__ == "__main__":
    main()
