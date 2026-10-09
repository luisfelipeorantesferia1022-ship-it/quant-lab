"""
Intraday futures bars for H10 (PREREGISTRATION_ICT.md).

FROM DATABENTO FILES TO ONE BAR TABLE PER INSTRUMENT
----------------------------------------------------
The download holds two continuous series per instrument: v.0 (each day's
volume leader) and v.1 (the runner-up). Databento switches the contract
behind each series at 00:00 UTC, which is 19:00 or 20:00 ET, in the middle
of a CME trading day. So the contract for trading day d is fixed here as the
one v.0 maps to at d's 09:30 ET open, and day d's bars, and day d-1's bars for
the previous-day high and low, are taken for THAT contract from the union of
v.0 and v.1. Contracts are identified by Databento's instrument_id.

CLOCK
    Times are converted to America/New_York. Trading day d runs 18:00 ET on
    the previous calendar day to 17:00 ET on day d, so trading_day =
    date(ts_et + 6 hours). Bars are stamped at their open; minutes with no
    trades have no bar.

FULL DAYS
    Trading days are NYSE sessions that close at 16:00 ET (exchange_calendars
    XNYS), so CME early-close days and holidays drop out, as registered.

DEGRADED DAYS (amendment I-A1)
    Databento flags data quality per UTC calendar date. A CME trading day
    spans two UTC dates (it starts at 22:00 or 23:00 UTC the evening before),
    so a trading day is treated as flagged if EITHER UTC date it overlaps is
    flagged. Each flagged trading day and the trading day after it are
    excluded. This reads the amendment conservatively.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ET = "America/New_York"
TICK = 0.25
INSTRUMENTS = ("ES", "NQ")


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def intraday_dir(root: Path | None = None) -> Path:
    return (root or _root()) / "data" / "intraday"


# --------------------------------------------------------------------------- #
# Raw files
# --------------------------------------------------------------------------- #


def read_series(path: Path) -> pd.DataFrame:
    """One DBN file -> ts_utc, instrument_id, open, high, low, close, volume."""
    import databento as db

    df = db.DBNStore.from_file(str(path)).to_df(map_symbols=False, price_type="float")
    df = df[["instrument_id", "open", "high", "low", "close", "volume"]].copy()
    df.index.name = "ts_utc"
    return df.reset_index()


def load_bars(inst: str, tag: str = "research", root: Path | None = None) -> pd.DataFrame:
    """Union of v.0 and v.1 for one instrument, with the v.0 flag kept.
    Columns: ts_et, trading_day, instrument_id, open, high, low, close, volume, in_v0."""
    d = intraday_dir(root)
    v0 = read_series(d / f"{inst}_v_0_ohlcv-1m_{tag}.dbn.zst")
    v1 = read_series(d / f"{inst}_v_1_ohlcv-1m_{tag}.dbn.zst")
    v0["in_v0"] = True
    v1["in_v0"] = False
    both = pd.concat([v0, v1], ignore_index=True)
    # The same contract can sit in v.0 at one time and v.1 at another, never
    # both at once; keep one row per (minute, contract), preferring v.0.
    both = both.sort_values(["ts_utc", "instrument_id", "in_v0"], ascending=[True, True, False])
    dup_mask = both.duplicated(["ts_utc", "instrument_id"], keep="first")
    both = both[~dup_mask]
    both["ts_et"] = both["ts_utc"].dt.tz_convert(ET)
    both["trading_day"] = (both["ts_et"] + pd.Timedelta(hours=6)).dt.tz_localize(None).dt.normalize()
    both = both.drop(columns="ts_utc").sort_values(["ts_et", "instrument_id"]).reset_index(drop=True)
    both.attrs["n_dupes_dropped"] = int(dup_mask.sum())
    return both


# --------------------------------------------------------------------------- #
# Calendar, contract choice, exclusions
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=4)
def full_sessions(start: str, end: str) -> pd.DatetimeIndex:
    """NYSE sessions closing at 16:00 ET, between start and end inclusive."""
    import exchange_calendars as xc

    cal = xc.get_calendar("XNYS", start=start, end=end)
    sch = cal.schedule.loc[start:end]
    close_et = sch["close"].dt.tz_convert(ET)
    full = close_et.dt.hour.eq(16) & close_et.dt.minute.eq(0)
    return pd.DatetimeIndex(sch.index[full.to_numpy()]).tz_localize(None).normalize()


def contract_by_day(bars: pd.DataFrame) -> pd.Series:
    """instrument_id that v.0 holds at each trading day's 09:30 ET bar (or the
    first v.0 bar after 09:30 that day). Index: trading_day."""
    t = bars["ts_et"]
    mins = t.dt.hour * 60 + t.dt.minute
    rth_v0 = bars[bars["in_v0"] & (mins >= 9 * 60 + 30) & (mins < 16 * 60)]
    first = rth_v0.groupby("trading_day", sort=True).first()
    return first["instrument_id"].astype("int64")


def degraded_trading_days(sessions: pd.DatetimeIndex, conditions_path: Path) -> tuple[set, set]:
    """(flagged, excluded) trading days under amendment I-A1."""
    rows = json.loads(Path(conditions_path).read_text(encoding="utf-8"))
    bad_utc = {pd.Timestamp(r["date"]) for r in rows if r.get("condition") != "available"}
    s = pd.DatetimeIndex(sorted(sessions))
    flagged = set()
    for i, d in enumerate(s):
        # session d spans UTC dates (previous calendar day evening) and d
        if d in bad_utc or (d - pd.Timedelta(days=1)) in bad_utc:
            flagged.add(d)
    # A flagged UTC date that falls on a non-session day (a Sunday, a holiday)
    # still touches the next session's evening start; the check above covers
    # Sunday -> Monday. Weekend Saturdays carry no trading.
    excluded = set(flagged)
    pos = {d: i for i, d in enumerate(s)}
    for d in flagged:
        i = pos[d]
        if i + 1 < len(s):
            excluded.add(s[i + 1])
    return flagged, excluded


def day_bars(bars: pd.DataFrame, contract: pd.Series) -> pd.DataFrame:
    """Bars of each trading day for that day's chosen contract only."""
    want = contract.rename("want").reset_index()
    m = bars.merge(want, on="trading_day", how="inner")
    return m[m["instrument_id"] == m["want"]].drop(columns="want")


def prev_day_bars(bars: pd.DataFrame, contract: pd.Series, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """For each trading day d, the bars of day d-1 (previous session in
    `sessions`... or the previous CME trading day present in the data) for
    d's contract. Adds column for_day = d."""
    days = pd.DatetimeIndex(sorted(bars["trading_day"].unique()))
    prev = pd.Series(days[:-1], index=days[1:])
    want = pd.DataFrame({"for_day": contract.index, "want": contract.to_numpy()})
    want["prev_day"] = want["for_day"].map(prev)
    m = bars.merge(want, left_on="trading_day", right_on="prev_day", how="inner")
    return m[m["instrument_id"] == m["want"]].drop(columns=["want", "prev_day"])
