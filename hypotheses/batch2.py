"""
Batch 2: monthly strategies (PREREGISTRATION_BATCH2.md).

    py hypotheses\\batch2.py H5.a              one variant, research phase (logged trial)
    py hypotheses\\batch2.py all               all 7, in registered order
    py hypotheses\\batch2.py H5.a --dry-run    synthetic data, throwaway ledger
    py hypotheses\\batch2.py H5.a --holdout    the one holdout look (only after a pass)

Every stock variant refuses to run unless data_check.py passed on the exact data
on disk. Stock variants are scored under BOTH delisting policies and pass only
if both pass; the ledger gets one row per variant (the worse of the two, with
both summaries attached), so a variant is never counted twice.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (ETF25, ROOT, Context, load_stock_panel, registered_params,  # noqa: E402
                    synthetic_store)
from quantsys.research import Events, Experiment, PriceStore, TrialLedger, report  # noqa: E402
from quantsys.research.config import load_config                                # noqa: E402

SHARADAR = ROOT / "data" / "sharadar"
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
PERF_DELIST = ("bankrupt", "liquidat", "regulatory")
SHUMWAY = -0.30
ORDER = ["H5.a", "H5.b", "H6.a", "H8.a", "H7.a", "H7.b", "H9.a"]


# --------------------------------------------------------------------------- #
# Costs (config costs, per side, as fractions)
# --------------------------------------------------------------------------- #


def per_side(asset: str) -> float:
    c = load_config()["costs"]
    return (c["half_spread_bps"][asset] + c["slippage_bps"] + c["regulatory_bps"]) / 1e4


def hedge_side() -> float:
    return load_config()["costs"]["hedge_leg_bps"] / 1e4


# --------------------------------------------------------------------------- #
# Calendar: signal at month-end d, enter at d+1, exit at the next entry
# --------------------------------------------------------------------------- #


def schedule(index: pd.DatetimeIndex) -> pd.DataFrame:
    s = index.to_series()
    ends = pd.DatetimeIndex(s.groupby(index.to_period("M")).max())
    pos = index.searchsorted(ends, side="right")
    ok = pos < len(index)
    ends, entries = ends[ok], index[pos[ok]]
    sched = pd.DataFrame({"signal": ends, "entry": entries})
    sched["exit"] = sched["entry"].shift(-1)
    return sched.dropna().reset_index(drop=True)


def in_scope(entry: pd.Timestamp, store: PriceStore) -> bool:
    if store.phase == "holdout":
        return store.research_start <= entry <= store.holdout_end
    a, b = store.score_window()
    return a <= entry <= b


# --------------------------------------------------------------------------- #
# Turning monthly picks into Events
# --------------------------------------------------------------------------- #


def perf_delisted(actions: pd.DataFrame | None) -> set[str]:
    if actions is None or actions.empty:
        return set()
    a = actions[actions["action"].astype(str).str.lower().str.contains("|".join(PERF_DELIST))]
    return set(a["ticker"])


def events_from_picks(sched, picks, close, eligible_sets, policy, perf, asset, hedge=True,
                      beta=None) -> Events:
    """picks[k]: Series name -> signed size for period k (index of sched).
    eligible_sets[k]: names forming the basket for period k."""
    raw = close
    filled = close.ffill()
    last_valid = close.apply(lambda c: c.last_valid_index())
    ps, hs = per_side(asset), (hedge_side() if hedge else 0.0)
    rows = []
    keys = list(picks)
    for n, k in enumerate(keys):
        r = sched.loc[k]
        e0, e1 = r["entry"], r["exit"]

        def window_ret(names):
            names = [t for t in names if t in raw.columns and pd.notna(raw.at[e0, t])]
            if not names:
                return pd.Series(dtype=float)
            p0 = raw.loc[e0, names]
            p1 = filled.loc[e1, names]
            ret = p1 / p0 - 1.0
            dead = [t for t in names if last_valid[t] is not None and last_valid[t] < e1]
            if policy == "shumway_minus30":
                for t in dead:
                    if t in perf:
                        ret[t] = (1.0 + ret[t]) * (1.0 + SHUMWAY) - 1.0
            return ret

        basket = window_ret(eligible_sets[k]) if hedge else pd.Series(dtype=float)
        bmean = float(basket.mean()) if len(basket) else 0.0
        pk = picks[k]
        rets = window_ret(list(pk.index))
        prev = picks[keys[n - 1]] if n > 0 else pd.Series(dtype=float)
        nxt = picks[keys[n + 1]] if n + 1 < len(keys) else pd.Series(dtype=float)
        for t, size in pk.items():
            if t not in rets.index or not np.isfinite(rets[t]):
                continue
            entered = not (t in prev.index and np.sign(prev[t]) == np.sign(size))
            leaves = not (t in nxt.index and np.sign(nxt[t]) == np.sign(size))
            cost = (ps + hs) * (int(entered) + int(leaves))
            b = bmean * (beta.at[r["signal"], t] if beta is not None else 1.0) if hedge else 0.0
            rows.append({"t0": e0, "t1": e1, "ret": float(rets[t]), "bench": b,
                         "cost": cost, "side": float(size), "ticker": t})
    df = pd.DataFrame(rows).set_index("t0")
    return Events(ret=df["ret"], t1=df["t1"], bench=df["bench"], cost=df["cost"],
                  group=df["ticker"], side=df["side"])


# --------------------------------------------------------------------------- #
# Stock hypotheses: H5, H6, H8
# --------------------------------------------------------------------------- #


def stock_inputs(store, p):
    panel = load_stock_panel(store, p["min_price"], p["min_dollar_vol_20d"])
    hist = panel.close.notna().cumsum()
    elig = panel.eligible & (hist >= p["min_history_sessions"])
    meta = store.meta_dir
    actions = pd.read_csv(meta / "actions.csv") if (meta / "actions.csv").exists() else None
    return panel, elig, perf_delisted(actions)


def stock_picks(variant, p, panel, elig, store):
    close = panel.close
    sched = schedule(close.index)
    sched = sched[[in_scope(e, store) for e in sched["entry"]]]
    beta = None
    exclude = set()
    if p["score"] == "mom_12_1":
        score = close.shift(p["skip"]) / close.shift(p["lookback"]) - 1.0
    elif p["score"] == "vol_252":
        lr = np.log(close).diff()
        score = lr.rolling(252, min_periods=200).std()
        rb = lr.where(elig).mean(axis=1)
        mx = lr.rolling(252, min_periods=200).mean()
        mb = rb.rolling(252, min_periods=200).mean()
        mxy = lr.mul(rb, axis=0).rolling(252, min_periods=200).mean()
        vb = rb.rolling(252, min_periods=200).var(ddof=0)
        beta = mxy.sub(mx.mul(mb, axis=0)).div(vb, axis=0)
    elif p["score"] == "gp_to_assets":
        sf1 = pd.read_csv(store.meta_dir / "sf1_art.csv", parse_dates=["datekey"])
        sf1 = sf1[(sf1["assets"] > 0) & sf1["gp"].notna()].sort_values("datekey")
        sec = store.sectors()
        exclude = {t for t in close.columns if str(sec.get(t, "")) in p["exclude_sectors"]}
        score = pd.DataFrame(np.nan, index=sched["signal"], columns=close.columns)
        for d in sched["signal"]:
            cut = d - pd.Timedelta(days=p["filing_lag_days"])
            known = sf1[(sf1["datekey"] <= cut) & (sf1["datekey"] >= d - pd.Timedelta(days=460))]
            last = known.groupby("ticker").tail(1).set_index("ticker")
            ga = (last["gp"] / last["assets"]).reindex(close.columns)
            score.loc[d] = ga.to_numpy()
    else:
        raise ValueError(p["score"])

    picks, eligible_sets = {}, {}
    q = p["quantile"]
    for k, r in sched.iterrows():
        d = r["signal"]
        e = elig.loc[d]
        names = [t for t in e.index[e.to_numpy()] if t not in exclude]
        s = score.loc[d, names].dropna()
        if beta is not None:
            s = s[beta.loc[d, s.index].notna()]
        if len(s) < 50:
            continue
        eligible_sets[k] = names
        if p["score"] == "vol_252":
            longs = s[s <= s.quantile(q)].index
        else:
            longs = s[s >= s.quantile(1 - q)].index
        pk = pd.Series(1.0, index=longs)
        if p.get("legs") == "long_short":
            shorts = s[s <= s.quantile(q)].index
            pk = pd.concat([pk, pd.Series(-1.0, index=shorts)])
        picks[k] = pk
    return sched, picks, eligible_sets, beta


def run_stock(ctx: Context, variant: str, p: dict) -> dict:
    hyp = variant.split(".")[0]
    panel, elig, perf = stock_inputs(ctx.store, p)
    sched, picks, esets, beta = stock_picks(variant, p, panel, elig, ctx.store)
    evs = {pol: events_from_picks(sched, picks, panel.close, esets, pol, perf, "stock",
                                  hedge=True, beta=beta)
           for pol in p["delisting_policies"]}
    print(f"   {len(evs['last_price'])} position-months over {len(picks)} months; "
          f"{len(perf)} names with performance-related delistings")
    return score_policies(ctx, hyp, variant, p, evs)


# --------------------------------------------------------------------------- #
# ETF hypotheses: H7 (trend vs buy-and-hold), H9 (sector rotation)
# --------------------------------------------------------------------------- #


def etf_close(store, names):
    ohlcv = store.ohlcv(names)
    return pd.DataFrame({t: d["Close"] for t, d in ohlcv.items()}).sort_index()


def run_h7(ctx: Context, variant: str, p: dict, etf_stores: dict) -> dict:
    evs, books = {}, {}
    for src, st in etf_stores.items():
        print(f"   ETF source: {src}")
        evs[src], books[src] = h7_events(p, st)
    return score_policies(ctx, "H7", variant, p, evs, book=books)


def h7_events(p: dict, etf_store: PriceStore):
    close = etf_close(etf_store, ETF25)
    sched = schedule(close.index)
    sched = sched[[in_scope(e, etf_store) for e in sched["entry"]]]
    vol = np.log(close).diff().rolling(p["vol_window"], min_periods=50).std() * np.sqrt(252)
    size_all = (p["vol_target"] / vol).clip(upper=p["size_cap"])
    month_close = close.groupby(close.index.to_period("M")).last()
    sma10 = month_close.rolling(10, min_periods=10).mean()
    ret12 = close / close.shift(252) - 1.0
    status, sizes = {}, {}
    for k, r in sched.iterrows():
        d = r["signal"]
        live = [t for t in close.columns if pd.notna(close.at[d, t]) and pd.notna(ret12.at[d, t])
                and pd.notna(size_all.at[d, t])]
        if p["signal"] == "ret_12m_positive":
            on = {t: bool(ret12.at[d, t] > 0) for t in live}
        else:
            per = d.to_period("M")
            on = {t: bool(month_close.at[per, t] > sma10.at[per, t]) for t in live
                  if pd.notna(sma10.at[per, t])}
        status[k] = on
        sizes[k] = {t: float(size_all.at[d, t]) for t in on}
    # Difference vs buy-and-hold: off months carry -size exposure; cost on flips only.
    ps = per_side("etf")
    keys = list(status)
    rows, filled = [], close.ffill()
    for n, k in enumerate(keys):
        r = sched.loc[k]
        for t, on in status[k].items():
            if on:
                continue
            p0, p1 = close.at[r["entry"], t], filled.at[r["exit"], t]
            if not (np.isfinite(p0) and np.isfinite(p1)):
                continue
            prev_on = status[keys[n - 1]].get(t, True) if n > 0 else True
            next_on = status[keys[n + 1]].get(t, True) if n + 1 < len(keys) else True
            cost = ps * (int(prev_on) + int(next_on))
            rows.append({"t0": r["entry"], "t1": r["exit"], "ret": p1 / p0 - 1.0, "bench": 0.0,
                         "cost": cost, "side": -sizes[k][t], "ticker": t})
    df = pd.DataFrame(rows).set_index("t0")
    ev = Events(ret=df["ret"], t1=df["t1"], bench=df["bench"], cost=df["cost"],
                group=df["ticker"], side=df["side"])
    print(f"   {len(ev)} ETF-months stepped aside, out of "
          f"{sum(len(v) for v in status.values())} ETF-months")
    trend_diagnostics(sched, status, sizes, close)
    book = {pd.Timestamp(sched.loc[k, "entry"]).normalize(): len(v) for k, v in status.items() if v}
    return ev, book


def trend_diagnostics(sched, status, sizes, close):
    """Not gated. Portfolio view: trend vs buy-and-hold, equal risk budget."""
    filled = close.ffill()
    t_r, b_r = [], []
    for k, on in status.items():
        r = sched.loc[k]
        rets = {t: filled.at[r["exit"], t] / close.at[r["entry"], t] - 1.0 for t in on
                if np.isfinite(close.at[r["entry"], t])}
        if not rets:
            continue
        w = {t: sizes[k][t] / len(rets) for t in rets}
        b_r.append(sum(w[t] * rets[t] for t in rets))
        t_r.append(sum(w[t] * rets[t] for t in rets if on[t]))

    def stats(x):
        x = np.asarray(x)
        eq = np.cumprod(1 + x)
        dd = float((eq / np.maximum.accumulate(eq) - 1).min())
        return (eq[-1] ** (12 / len(x)) - 1, x.std() * np.sqrt(12),
                x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan, dd)
    for name, x in (("trend", t_r), ("buy&hold", b_r)):
        a, v, s, dd = stats(x)
        print(f"   [diagnostic] {name:9} ann {a:+.2%}  vol {v:.2%}  Sharpe {s:.2f}  max DD {dd:.1%}")


def run_h9(ctx: Context, variant: str, p: dict, etf_stores: dict) -> dict:
    evs = {}
    for src, st in etf_stores.items():
        evs[src] = h9_events(p, st)
        print(f"   ETF source {src}: {len(evs[src])} sector-months")
    return score_policies(ctx, "H9", variant, p, evs)


def h9_events(p: dict, etf_store: PriceStore):
    close = etf_close(etf_store, SECTORS)
    sched = schedule(close.index)
    sched = sched[[in_scope(e, etf_store) for e in sched["entry"]]]
    score = close.shift(p["skip"]) / close.shift(p["lookback"]) - 1.0
    picks, esets = {}, {}
    for k, r in sched.iterrows():
        s = score.loc[r["signal"]].dropna()
        if len(s) < p["top_n"] + 2:
            continue
        esets[k] = list(s.index)
        picks[k] = pd.Series(1.0, index=s.sort_values(ascending=False).index[: p["top_n"]])
    return events_from_picks(sched, picks, close, esets, "last_price", set(), "etf", hedge=True)


# --------------------------------------------------------------------------- #
# Scoring: one ledger row per variant, worse policy decides
# --------------------------------------------------------------------------- #


def portfolio_dsr(ev: Events, book: dict | None, n_trials: int) -> dict:
    """Amendment B1: DSR on the PORTFOLIO's return per period.

    One return per holding period: net P&L of every position opened that
    period, divided by the book size (the number of positions, or for H7 the
    number of live ETF sleeves). Periods do not overlap, so T = number of
    periods. The hurdle uses the null sampling variance of a Sharpe ratio,
    1/T, and every research trial on the ledger (all batches) as N:
        SR0 = sqrt(1/T) * [(1-g) Z(1-1/N) + g Z(1-1/(N e))]
    """
    from quantsys.backtest import sharpe_ratio
    from quantsys.backtest.module_5_validation import EULER_MASCHERONI
    from quantsys.research.stats import psr_at
    from scipy.stats import norm
    pos = ev.side.to_numpy()
    net = pos * (ev.ret.to_numpy() - ev.bench.to_numpy()) - np.abs(pos) * ev.cost.to_numpy()
    period = pd.DatetimeIndex(ev.ret.index).normalize()
    s = pd.Series(net, index=period).groupby(level=0).sum()
    if book:
        # every period of the book counts: a month with no position is a 0 return
        denom = pd.Series(book).sort_index()
        r = (s.reindex(denom.index).fillna(0.0) / denom).dropna()
    else:
        r = (s / pd.Series(period).value_counts().reindex(s.index)).dropna()
    T = len(r)
    N = max(n_trials, 2)
    g = EULER_MASCHERONI
    sr0 = np.sqrt(1.0 / T) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    sr = sharpe_ratio(r.to_numpy())
    return {"periods": T, "sr_monthly": sr, "sr_annual": sr * np.sqrt(12), "sr0": float(sr0),
            "n_trials": N, "dsr": psr_at(r.to_numpy(), float(sr0), T),
            "mean_monthly": float(r.mean())}


def apply_b1(res: dict, ev: Events, book: dict | None, n_trials: int, min_dsr: float) -> dict:
    """Replace the event-level DSR check with the portfolio-level one (B1)."""
    pdsr = portfolio_dsr(ev, book, n_trials)
    res["event_level_dsr"] = res.get("dsr")
    res["portfolio"] = pdsr
    res["dsr"] = pdsr["dsr"]
    checks = []
    for name, val, thr, ok in res["checks"]:
        if name.startswith("DSR"):
            name, val, ok = "DSR (portfolio, B1)", pdsr["dsr"], bool(pdsr["dsr"] >= min_dsr)
        checks.append((name, val, thr, ok))
    res["checks"] = checks
    if res["verdict"] != "EXPLORATORY":
        res["verdict"] = "PASS" if all(c[3] for c in checks) else "FAIL"
    return res


def score_policies(ctx: Context, hyp: str, variant: str, p: dict, evs: dict,
                   book: dict | None = None) -> dict:
    results = {}
    n_trials = len(ctx.ledger.research_trials()) + 1
    min_dsr = load_config()["gate"]["min_dsr"]
    for pol, ev in evs.items():
        exp = ctx.experiment(hyp, variant, p)
        exp.log = False
        if ctx.phase == "holdout":
            t0 = pd.DatetimeIndex(ev.ret.index)
            hs = ctx.store.holdout_start
            train = ev.slice((t0 < hs) & (pd.DatetimeIndex(ev.t1) < hs))
            test = ev.slice(t0 >= hs)
            results[pol] = exp.run_holdout(train, test, None)
        else:
            bk = book.get(pol) if isinstance(book, dict) and pol in book else book
            results[pol] = apply_b1(exp.run(ev, None), ev, bk, n_trials, min_dsr)
            pf = results[pol]["portfolio"]
            print(f"   portfolio ({pol}): {pf['periods']} months, mean {pf['mean_monthly']:+.3%}/mo, "
                  f"Sharpe {pf['sr_annual']:.2f}/yr, hurdle SR0 {pf['sr0'] * np.sqrt(12):.2f}/yr "
                  f"over {pf['n_trials']} trials, DSR {pf['dsr']:.3f}")
    worse_pol = min(results, key=lambda k: (results[k]["mean_net"]
                                            if np.isfinite(results[k]["mean_net"]) else -1e9))
    res = dict(results[worse_pol])
    all_pass = all(r["verdict"] == "PASS" for r in results.values())
    res["verdict"] = "PASS" if all_pass else ("EXPLORATORY" if res["verdict"] == "EXPLORATORY"
                                              else "FAIL")
    res["policies"] = {k: {"verdict": r["verdict"], "mean_net": r["mean_net"],
                           "t_net": r["t_net"], "dsr": r.get("dsr", r.get("psr_net"))}
                       for k, r in results.items()}
    res["scored_policy"] = worse_pol
    exp = ctx.experiment(hyp, variant, p)
    exp._record(res)
    tag = " [DRY RUN]" if ctx.dry_run else ""
    for pol, r in results.items():
        print(report(r, f"{variant}{tag}  delisting policy: {pol}"))
    print(f"\n   {variant}: {'PASS' if all_pass else 'FAIL'} "
          f"(must pass under every case: {', '.join(results)}; scored on the worse, {worse_pol})")
    return res


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #


def synthetic_sharadar(d: Path, seed: int = 0, momentum: float = 0.0) -> None:
    """Synthetic store in the Sharadar layout. `momentum` > 0 plants a
    persistent drift per name (a real momentum effect) for the can-it-say-yes
    check; 0 gives pure noise."""
    synthetic_store(d, n=120, seed=seed)
    rng = np.random.default_rng(seed + 1)
    names = [f"S{i:03d}" for i in range(120)]
    if momentum:
        for t in names:
            f = d / "daily" / f"{t}.csv"
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            n = len(df)
            mu = np.repeat(rng.normal(0, momentum, n // 126 + 1), 126)[:n]
            mu = pd.Series(mu).rolling(1).mean().to_numpy()
            adj = np.exp(np.cumsum(mu))
            for c in ["Open", "High", "Low", "Close"]:
                df[c] = df[c] * adj
            df.to_csv(f)
    pd.DataFrame({"ticker": names, "isdelisted": ["Y" if i % 10 == 9 else "N" for i in range(120)],
                  "name": names, "lastpricedate": None}).to_csv(d / "meta" / "tickers.csv", index=False)
    pd.DataFrame({"date": ["2015-01-02"], "action": ["bankruptcyliquidation"],
                  "ticker": ["S009"]}).to_csv(d / "meta" / "actions.csv", index=False)
    rows = []
    for t in names:
        for q in pd.date_range("2004-03-31", "2026-06-30", freq="QE"):
            assets = rng.uniform(1e9, 1e11)
            rows.append({"ticker": t, "dimension": "ART", "calendardate": q,
                         "datekey": q + pd.Timedelta(days=45), "gp": assets * rng.uniform(0.05, 0.5),
                         "assets": assets})
    pd.DataFrame(rows).to_csv(d / "meta" / "sf1_art.csv", index=False)


def contexts(phase: str, dry_run: bool, momentum: float = 0.0):
    """(stock context, ETF store)."""
    if not dry_run:
        return (Context(PriceStore(phase, data_dir=SHARADAR), TrialLedger(), False, phase),
                {"yahoo": PriceStore(phase), "sharadar_sfp": PriceStore(phase, data_dir=SHARADAR)})
    d = Path(tempfile.gettempdir()) / f"quant_dry_b2_{int(momentum * 1e5)}"
    if not (d / "meta" / "sf1_art.csv").exists():
        synthetic_sharadar(d, momentum=momentum)
    prereg = d / "prereg.json"
    prereg.write_text((ROOT / "config" / "preregistration.json").read_text())
    st = PriceStore(phase, data_dir=d)
    return Context(st, TrialLedger(d / "trials.jsonl", prereg), True, phase), {"synthetic": st}


def run_variant(variant: str, phase: str = "research", dry_run: bool = False,
                momentum: float = 0.0) -> dict:
    p = registered_params(variant)
    hyp = variant.split(".")[0]
    ctx, etf_stores = contexts(phase, dry_run, momentum)
    print(f"\n{'#' * 78}\n# {variant}{'  [DRY RUN]' if dry_run else ''}\n{'#' * 78}")
    if hyp in ("H5", "H6", "H8"):
        if not dry_run:
            from data_check import require_pass
            require_pass(SHARADAR)
        return run_stock(ctx, variant, p)
    if hyp == "H7":
        return run_h7(ctx, variant, p, etf_stores)
    if hyp == "H9":
        return run_h9(ctx, variant, p, etf_stores)
    raise SystemExit(f"{variant} is not a batch 2 variant")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", help="H5.a ... H9.a, or 'all'")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    todo = ORDER if a.variant == "all" else [a.variant]
    for v in todo:
        try:
            run_variant(v, "holdout" if a.holdout else "research", a.dry_run)
        except SystemExit as exc:
            print(f"   {v} stopped: {exc}")


if __name__ == "__main__":
    main()
