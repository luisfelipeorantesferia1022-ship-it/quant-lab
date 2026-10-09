"""
Shared plumbing for the pre-registered hypotheses (PREREGISTRATION.md).

Every hypothesis builds the same thing, an `Events` table, from the same panel
with the same definitions of liquidity, entry lag, basket and cost. Those
definitions live here so H1 and H4 cannot quietly disagree about what "liquid"
or "the basket" means.

DRY RUN
    `--dry-run` builds a small synthetic store (random walks, so no edge) in a
    temp folder and scores against a throwaway ledger. It exercises every line
    of a hypothesis without reading real data and without consuming a trial.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantsys.research import Events, Experiment, PriceStore, TrialLedger, report  # noqa: E402
from quantsys.research.config import load_config                                   # noqa: E402
from quantsys.research.costs import round_trip_cost                               # noqa: E402
from quantsys.research.events import basket_returns                               # noqa: E402
from quantsys.research.store import coverage_report                              # noqa: E402

ETF25 = ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP",
         "XLU", "XLV", "XLY", "XLRE", "XLC", "TLT", "IEF", "GLD", "SLV", "EFA",
         "EEM", "VNQ", "HYG", "LQD", "USO"]


# --------------------------------------------------------------------------- #
# Context: which store, which ledger
# --------------------------------------------------------------------------- #


@dataclass
class Context:
    store: PriceStore
    ledger: TrialLedger
    dry_run: bool
    phase: str

    def experiment(self, hypothesis: str, variant: str, params: dict) -> Experiment:
        return Experiment(hypothesis, variant, params, phase=self.phase,
                          data_fingerprint=self.store.fingerprint(), ledger=self.ledger)


def registered_params(variant: str) -> dict:
    reg = TrialLedger().registered(variant)
    if reg is None:
        raise SystemExit(f"{variant} is not pre-registered.")
    return reg["params"]


def make_context(phase: str = "research", dry_run: bool = False, seed: int = 0,
                 data: str = "yahoo") -> Context:
    if not dry_run and data == "sharadar":
        # Amendment B3: batch 1 variants re-run on Sharadar, gated by the
        # batch 2 data check exactly like the batch 2 stock tests.
        sys.path.insert(0, str(ROOT))
        from data_check import SHARADAR, require_pass
        require_pass()
        return Context(PriceStore(phase, data_dir=SHARADAR), TrialLedger(), False, phase)
    if not dry_run:
        store = PriceStore(phase)
        if not store.available():
            raise SystemExit("No price files in data/raw/daily. Run: py fetch_data.py")
        return Context(store, TrialLedger(), False, phase)
    # One synthetic store and one throwaway ledger per machine, reused across
    # dry runs, so a dry holdout can follow a dry research run like the real one.
    d = Path(tempfile.gettempdir()) / "quant_dry_run"
    if not (d / "meta" / "manifest.json").exists():
        synthetic_store(d, seed=seed)
    prereg = d / "prereg.json"
    shutil.copy(ROOT / "config" / "preregistration.json", prereg)
    return Context(PriceStore(phase, data_dir=d), TrialLedger(d / "trials.jsonl", prereg),
                   True, phase)


def synthetic_store(d: Path, n: int = 60, start: str = "2004-01-02", end: str = "2026-09-30",
                    seed: int = 0) -> None:
    """Random-walk OHLCV for n fake stocks plus the ETF list, a membership file
    with turnover (names leaving and joining) and sectors. No edge anywhere."""
    rng = np.random.default_rng(seed)
    (d / "daily").mkdir(parents=True, exist_ok=True)
    (d / "meta").mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range(start, end)
    m = rng.normal(0.0003, 0.011, len(idx))
    sectors, members = [], []
    names = [f"S{i:03d}" for i in range(n)] + ETF25
    for k, t in enumerate(names):
        beta = rng.uniform(0.6, 1.4)
        r = beta * m + rng.normal(0, 0.015 if k < n else 0.006, len(idx))
        c = 50 * np.exp(np.cumsum(r))
        rng_w = np.abs(rng.normal(0, 0.008, len(idx))) + 0.001
        df = pd.DataFrame({"Open": c * (1 + rng.normal(0, 0.002, len(idx))),
                           "High": c * (1 + rng_w), "Low": c * (1 - rng_w), "Close": c,
                           "Volume": rng.uniform(1e6, 5e6, len(idx))}, index=idx.rename("Date"))
        if k < n and k % 10 == 9:                       # some names die mid-sample
            df = df.iloc[: len(idx) // 2]
        df.to_csv(d / "daily" / f"{t}.csv")
        if k < n:
            sectors.append({"ticker": t, "sector": f"Sector{k % 5}"})
            s = idx[0] if k % 7 else idx[len(idx) // 3]
            e = idx[len(df) - 1] if k % 10 == 9 else pd.NaT
            members.append({"ticker": t, "start": s, "end": e})
    pd.DataFrame(sectors).to_csv(d / "meta" / "sp500_sectors.csv", index=False)
    pd.DataFrame(members).to_csv(d / "meta" / "sp500_membership.csv", index=False)
    (d / "meta" / "manifest.json").write_text(json.dumps({"synthetic": True, "seed": seed}))


# --------------------------------------------------------------------------- #
# Panels and the eligible universe
# --------------------------------------------------------------------------- #


@dataclass
class Panel:
    ohlcv: dict[str, pd.DataFrame]
    close: pd.DataFrame
    volume: pd.DataFrame
    member: pd.DataFrame          # S&P 500 member that day
    eligible: pd.DataFrame        # member AND liquid AND priced that day


def load_stock_panel(store: PriceStore, min_price: float, min_dollar_vol_20d: float) -> Panel:
    mem = store.membership()
    if mem is None:
        raise SystemExit("sp500_membership.csv missing. Run: py fetch_data.py")
    tickers = sorted(set(mem["ticker"]) & set(store.available()))
    ohlcv = store.ohlcv(tickers)
    close = pd.DataFrame({t: d["Close"] for t, d in ohlcv.items()}).sort_index()
    volume = pd.DataFrame({t: d["Volume"] for t, d in ohlcv.items()}).reindex(close.index)
    member = store.members_mask(close.index, list(close.columns))
    dvol = (close * volume).rolling(20, min_periods=15).mean()
    eligible = member & close.notna() & (close >= min_price) & (dvol >= min_dollar_vol_20d)

    cov = coverage_report(store, store.members_mask(close.index, sorted(set(mem["ticker"]))))
    print(f"   universe: {cov['member_tickers']} member tickers, "
          f"{cov['tickers_without_prices']} with no price file "
          f"({cov['member_days_lost_pct']:.1f}% of member-days lost)")
    if cov["examples"]:
        print(f"   e.g. missing: {', '.join(cov['examples'][:10])}")
    return Panel(ohlcv, close, volume, member, eligible)


def next_session(index: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The session after each date (the one-day execution lag). Dates on the
    last session have no successor and are dropped."""
    pos = index.searchsorted(dates, side="right")
    ok = pos < len(index)
    return pd.DatetimeIndex(index[pos[ok]])


def in_window(ts: pd.DatetimeIndex, store: PriceStore) -> np.ndarray:
    """Event starts to build. In the holdout phase this spans research AND
    holdout, because the holdout run trains on the former and scores the
    latter (split_for_holdout separates and purges them)."""
    if store.phase == "holdout":
        a, b = store.research_start, store.holdout_end
    else:
        a, b = store.score_window()
    return np.asarray((ts >= a) & (ts <= b))


# --------------------------------------------------------------------------- #
# Indicators (all causal: value at d uses bars <= d)
# --------------------------------------------------------------------------- #


def wilder_rsi(close: pd.DataFrame | pd.Series, window: int = 14):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rsi = 100.0 - 100.0 / (1.0 + ag / al)
    return rsi.where(~(ag.eq(0) & al.eq(0)), 50.0)


def realized_vol(close, window: int = 20):
    return np.log(close).diff().rolling(window, min_periods=window - 2).std() * np.sqrt(252)


# --------------------------------------------------------------------------- #
# Assemble Events from per-ticker label frames
# --------------------------------------------------------------------------- #


def assemble(parts: list[pd.DataFrame], panel_close: pd.DataFrame,
             basket_mask: pd.DataFrame | None, ohlcv: dict[str, pd.DataFrame],
             feature_cols: list[str] | None = None, asset: str = "stock") -> Events:
    """parts: frames indexed by t0 with columns ret, t1, side, ticker [+ features]."""
    df = pd.concat([p for p in parts if len(p)], axis=0)
    if df.empty:
        raise SystemExit("No events were generated.")
    df = df.sort_index(kind="stable")
    t0 = pd.DatetimeIndex(df.index)
    t1 = pd.DatetimeIndex(df["t1"])
    bench = basket_returns(panel_close, t0, t1, basket_mask)
    cost = np.full(len(df), np.nan)
    for tk, rows in df.groupby("ticker").indices.items():
        c = round_trip_cost(ohlcv[tk], t0[rows], hedged=True, asset=asset)
        cost[rows] = c.to_numpy()
    X = df[feature_cols] if feature_cols else None
    return Events(ret=df["ret"], t1=df["t1"], bench=pd.Series(bench, index=df.index),
                  cost=pd.Series(cost, index=df.index), group=df["ticker"],
                  side=df["side"], X=X)


def run_and_report(ctx: Context, hypothesis: str, variant: str, params: dict,
                   ev: Events, engine_factory=None, train: Events | None = None) -> dict:
    exp = ctx.experiment(hypothesis, variant, params)
    tag = " [DRY RUN, synthetic data, not logged to the real ledger]" if ctx.dry_run else ""
    if ctx.phase == "holdout":
        res = exp.run_holdout(train, ev, engine_factory)
    else:
        res = exp.run(ev, engine_factory)
    print(report(res, f"{variant}{tag}"))
    return res


def split_for_holdout(ev: Events, store: PriceStore) -> tuple[Events, Events]:
    """Train on events that start AND resolve before the holdout; test on
    events that start inside it. Labels that straddle the boundary are purged."""
    hs = store.holdout_start
    t0 = pd.DatetimeIndex(ev.ret.index)
    t1 = pd.DatetimeIndex(ev.t1)
    train = ev.slice((t0 < hs) & (t1 < hs) & (t0 >= store.research_start))
    test = ev.slice(t0 >= hs)
    return train, test
