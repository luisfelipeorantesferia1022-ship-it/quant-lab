"""
Point-in-time S&P 500 membership, reconstructed from Wikipedia.

The screener used TODAY's constituent list. In a backtest that is survivorship
bias: every name in it survived to 2026, so a 2010 test only ever buys future
winners. Wikipedia keeps two tables, the current list and a dated log of
additions and removals. Walking that log backwards from today rebuilds who was
in the index on each past date.

ALGORITHM
    Start from today's members, each with an open interval [?, None).
    Walk the change log newest -> oldest. At change date d:
        added A     A was NOT a member before d: close its start at d.
        removed R   R WAS a member before d: open a new interval [?, d).
    Whatever is still open at the end has been a member since before the log
    begins; its start is set to `since`.

KNOWN LIMITS (reported, not hidden)
  * The log is incomplete before ~2000 and occasionally misses a change.
  * Ticker renames (FB -> META) can appear as an add and a remove, or not at
    all. The coverage report counts members with no price file either way.
  * Membership fixes WHO is in the universe. Whether Yahoo still serves prices
    for removed names is a separate hole, counted by store.coverage_report.
"""

from __future__ import annotations

import io

import pandas as pd


def yahoo_symbol(t: str) -> str:
    return str(t).strip().replace(".", "-")


def parse_wikipedia(html: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(current, changes) from the 'List of S&P 500 companies' page HTML.

    current: ticker, security, sector
    changes: date, added, removed   (tickers in Yahoo form, '' when absent)
    """
    tables = pd.read_html(io.StringIO(html))
    cur = tables[0]
    current = pd.DataFrame({
        "ticker": cur["Symbol"].map(yahoo_symbol),
        "security": cur["Security"],
        "sector": cur["GICS Sector"],
    })

    ch = None
    for t in tables[1:]:
        cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        if any("Added" in c for c in cols) and any("Removed" in c for c in cols):
            ch = t.copy()
            ch.columns = cols
            break
    if ch is None:
        raise ValueError("Change log table not found on the page.")

    def col(*words):
        for c in ch.columns:
            if all(w in c for w in words):
                return c
        raise KeyError(words)

    changes = pd.DataFrame({
        "date": pd.to_datetime(ch[col("Date")], errors="coerce"),
        "added": ch[col("Added", "Ticker")].fillna("").map(lambda x: yahoo_symbol(x) if x else ""),
        "removed": ch[col("Removed", "Ticker")].fillna("").map(lambda x: yahoo_symbol(x) if x else ""),
    }).dropna(subset=["date"])
    changes = changes.replace({"nan": ""})
    return current, changes.sort_values("date").reset_index(drop=True)


def reconstruct_membership(current: list[str], changes: pd.DataFrame,
                           since: str = "1990-01-01") -> pd.DataFrame:
    """Membership intervals [start, end). end is NaT for current members."""
    open_start: dict[str, list] = {}      # ticker -> interval dict awaiting a start
    intervals = []
    for t in current:
        iv = {"ticker": t, "start": None, "end": pd.NaT}
        intervals.append(iv)
        open_start[t] = iv
    for row in changes.sort_values("date", ascending=False).itertuples(index=False):
        d = pd.Timestamp(row.date)
        if row.added:
            iv = open_start.pop(row.added, None)
            if iv is not None:
                iv["start"] = d
        if row.removed and row.removed not in open_start:
            iv = {"ticker": row.removed, "start": None, "end": d}
            intervals.append(iv)
            open_start[row.removed] = iv
    for iv in intervals:
        if iv["start"] is None:
            iv["start"] = pd.Timestamp(since)
    out = pd.DataFrame(intervals)
    out = out[out["end"].isna() | (out["end"] > out["start"])]
    return out.sort_values(["ticker", "start"]).reset_index(drop=True)


def members_on(membership: pd.DataFrame, date) -> set[str]:
    d = pd.Timestamp(date)
    m = membership
    live = (m["start"] <= d) & (m["end"].isna() | (m["end"] > d))
    return set(m.loc[live, "ticker"])
