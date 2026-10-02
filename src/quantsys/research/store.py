"""
On-disk price store with a locked holdout.

WHY THIS EXISTS
---------------
The bridge scripts re-downloaded from Yahoo on every run, so two runs that were
meant to test "the same events" could be looking at different data (a late
dividend adjustment, one extra session). A result that cannot be reproduced
cannot be audited. Everything now reads from files written once by
`fetch_data.py`, and every result records the fingerprint of the data it used.

THE HOLDOUT LOCK
----------------
Every date on or after `holdout_start` is invisible in the default "research"
phase: rows are cut at load time, before any feature or label can see them.
The only way in is phase="holdout", which the trial ledger permits ONCE per
hypothesis, for a variant that already ran in research. Looking at the holdout
to choose between variants would turn it into more training data; the lock
makes that a deliberate, logged act instead of an accident.

File layout (written by fetch_data.py)
--------------------------------------
    data/raw/daily/<TICKER>.csv         Date, Open, High, Low, Close, Volume
                                        (split- and dividend-adjusted)
    data/raw/meta/manifest.json         per-file sha256, rows, first/last date
    data/raw/meta/sp500_membership.csv  ticker, start, end  (point-in-time)
    data/raw/meta/sp500_sectors.csv     ticker, sector      (GICS, current)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantsys.research.config import ROOT, load_config

PHASES = ("research", "holdout")


class HoldoutLocked(RuntimeError):
    """Raised when code asks for holdout data outside the holdout phase."""


def _safe_name(ticker: str) -> str:
    return ticker.replace("/", "_").replace("^", "IDX_")


class PriceStore:
    """Read-only access to the fetched daily panel.

    phase="research"  dates in [research_start - warmup, holdout_start)
    phase="holdout"   dates in [research_start - warmup, holdout_end]
                      (history before the holdout is needed for warm-up;
                      only events STARTING in the holdout are scored)
    """

    def __init__(self, phase: str = "research", data_dir: str | Path | None = None,
                 config: dict | None = None):
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        self.cfg = config or load_config()
        self.phase = phase
        self.dir = Path(data_dir) if data_dir else ROOT / self.cfg["data_dir"]
        self.holdout_start = pd.Timestamp(self.cfg["holdout_start"])
        self.holdout_end = pd.Timestamp(self.cfg["holdout_end"])
        self.research_start = pd.Timestamp(self.cfg["research_start"])

    # ------------------------------------------------------------------ paths
    @property
    def daily_dir(self) -> Path:
        return self.dir / "daily"

    @property
    def meta_dir(self) -> Path:
        return self.dir / "meta"

    def available(self) -> list[str]:
        if not self.daily_dir.exists():
            return []
        return sorted(p.stem for p in self.daily_dir.glob("*.csv"))

    # ------------------------------------------------------------------ dates
    def last_visible(self) -> pd.Timestamp:
        if self.phase == "research":
            return self.holdout_start - pd.Timedelta(days=1)
        return self.holdout_end

    def score_window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Event START dates that may be scored in this phase."""
        if self.phase == "research":
            return self.research_start, self.holdout_start - pd.Timedelta(days=1)
        return self.holdout_start, self.holdout_end

    def _cut(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[df.index <= self.last_visible()]

    # ------------------------------------------------------------------ loads
    def load(self, ticker: str) -> pd.DataFrame | None:
        """One ticker's OHLCV, holdout rows removed in research phase."""
        p = self.daily_dir / f"{_safe_name(ticker)}.csv"
        if not p.exists():
            return None
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df[["Open", "High", "Low", "Close", "Volume"]].astype("float64")
        df = df[df["Close"] > 0]
        return self._cut(df)

    def panel(self, tickers: list[str], field: str = "Close") -> pd.DataFrame:
        """date x ticker frame of one field. Missing tickers are reported, not
        silently dropped: the returned frame carries `.attrs['missing']`."""
        cols, missing = {}, []
        for t in tickers:
            df = self.load(t)
            if df is None or df.empty:
                missing.append(t)
                continue
            cols[t] = df[field]
        out = pd.DataFrame(cols).sort_index()
        out.attrs["missing"] = missing
        return out

    def ohlcv(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        out = {}
        for t in tickers:
            df = self.load(t)
            if df is not None and not df.empty:
                out[t] = df
        return out

    # ------------------------------------------------------------- membership
    def membership(self) -> pd.DataFrame | None:
        p = self.meta_dir / "sp500_membership.csv"
        if not p.exists():
            return None
        m = pd.read_csv(p, parse_dates=["start", "end"])
        return m

    def members_mask(self, index: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
        """date x ticker bool: was the ticker an S&P 500 member on that date?

        Intervals are [start, end). A ticker with no membership rows is False
        everywhere. This removes survivorship from the UNIVERSE; whether the
        PRICES of removed names exist is a separate question, answered by
        `coverage_report`.
        """
        mem = self.membership()
        mask = pd.DataFrame(False, index=index, columns=tickers)
        if mem is None:
            raise FileNotFoundError("sp500_membership.csv missing; run fetch_data.py")
        for row in mem.itertuples(index=False):
            if row.ticker not in mask.columns:
                continue
            end = row.end if pd.notna(row.end) else index.max() + pd.Timedelta(days=1)
            sel = (index >= row.start) & (index < end)
            mask.loc[sel, row.ticker] = True
        return mask

    def sectors(self) -> pd.Series:
        p = self.meta_dir / "sp500_sectors.csv"
        if not p.exists():
            return pd.Series(dtype=object)
        s = pd.read_csv(p)
        return s.set_index("ticker")["sector"]

    # ----------------------------------------------------------- provenance
    def fingerprint(self) -> str:
        """sha256 of the manifest. Recorded with every trial, so a result can
        be tied to the exact bytes it was computed from."""
        p = self.meta_dir / "manifest.json"
        if not p.exists():
            return "no-manifest"
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    def manifest(self) -> dict:
        p = self.meta_dir / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}


def coverage_report(store: PriceStore, mask: pd.DataFrame) -> dict:
    """How many member-days have no price. Survivorship walks back in through
    the price layer: a delisted name that Yahoo no longer serves is a member
    with no bars. This counts those holes instead of hiding them."""
    have = set(store.available())
    member_days = mask.sum()
    no_file = [t for t in mask.columns if member_days[t] > 0 and t not in have]
    total = float(member_days.sum())
    lost = float(member_days[no_file].sum()) if no_file else 0.0
    return {
        "member_tickers": int((member_days > 0).sum()),
        "tickers_without_prices": len(no_file),
        "member_days_lost_pct": 100.0 * lost / total if total else np.nan,
        "examples": no_file[:15],
    }
