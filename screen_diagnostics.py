"""
SCREEN DIAGNOSTICS — interrogate what tier1_screener.py just handed you.

The screener ranks candidates by 20-day realized volatility. This script asks
whether that volatility is real (a genuinely choppy stock) or an artifact of
one catastrophic session still sitting inside the 20-day window.

It also groups the watchlist by sector, because a screen that returns nine
utilities has not found nine ideas. It has found one.

Run it AFTER the screener:   py screen_diagnostics.py

Reads watchlist.txt from this folder. Needs yfinance (same as the screener).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

VOL_WINDOW = 20
TRADING_DAYS = 252
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WATCHLIST = Path(__file__).with_name("watchlist.txt")

# A single day this large inside the window is treated as a gap event, not vol.
GAP_THRESHOLD_PCT = 8.0


def load_watchlist() -> list[str]:
    if not WATCHLIST.exists():
        raise SystemExit("watchlist.txt not found — run tier1_screener.py first.")
    return [t.strip() for t in WATCHLIST.read_text().split("\n") if t.strip()]


def fetch_sectors(tickers: list[str]) -> pd.Series:
    """Sector per ticker, scraped from the same Wikipedia table the screener uses."""
    try:
        resp = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        resp.raise_for_status()
        table = pd.read_html(io.StringIO(resp.text))[0]
        table["Symbol"] = table["Symbol"].str.replace(".", "-", regex=False).str.strip()
        return table.set_index("Symbol")["GICS Sector"].reindex(tickers).fillna("Unknown")
    except Exception as exc:                                  # noqa: BLE001
        print(f"   (sector lookup failed: {exc})")
        return pd.Series("Unknown", index=tickers)


def main() -> None:
    tickers = load_watchlist()
    print(f"Loaded {len(tickers)} tickers from watchlist.txt\n")

    raw = yf.download(tickers, period="6mo", interval="1d", auto_adjust=True,
                      group_by="column", threads=True, progress=False)
    closes = raw["Close"].sort_index()

    log_ret = np.log(closes / closes.shift(1))
    recent = log_ret.tail(VOL_WINDOW)          # the exact window the screener used

    rows = []
    for t in tickers:
        if t not in recent.columns:
            continue
        r = recent[t].dropna()
        if len(r) < VOL_WINDOW - 2:
            continue

        full_vol = r.std() * np.sqrt(TRADING_DAYS) * 100

        # Drop the single largest-magnitude day and recompute.
        worst_pos = r.abs().idxmax()
        trimmed = r.drop(worst_pos)
        trimmed_vol = trimmed.std() * np.sqrt(TRADING_DAYS) * 100

        worst_move = r.loc[worst_pos] * 100
        # How much of the reported volatility evaporates with one day removed?
        gap_share = (full_vol - trimmed_vol) / full_vol * 100 if full_vol else 0.0

        rows.append({
            "Ticker": t,
            "Vol_%": full_vol,
            "Vol_ex_worst_%": trimmed_vol,
            "Worst_day_%": worst_move,
            "Worst_day": str(worst_pos.date()),
            "Gap_driven_%": gap_share,
        })

    df = pd.DataFrame(rows).sort_values("Vol_%", ascending=False)

    print("=" * 88)
    print(" VOLATILITY DECOMPOSITION — is the vol real, or is it one bad day?")
    print("=" * 88)
    print(df.to_string(index=False, formatters={
        "Vol_%": "{:8.1f}".format,
        "Vol_ex_worst_%": "{:8.1f}".format,
        "Worst_day_%": "{:8.1f}".format,
        "Gap_driven_%": "{:8.1f}".format,
    }))

    flagged = df[(df["Worst_day_%"].abs() > GAP_THRESHOLD_PCT)]
    print(f"\n   {len(flagged)} of {len(df)} names moved more than "
          f"{GAP_THRESHOLD_PCT:.0f}% in a single session inside the window.")
    if len(flagged):
        print("   These are event-driven, not choppy. A mean-reversion bounce thesis")
        print("   assumes noise; a gap of this size is usually a repricing.")
        print(f"   -> {', '.join(flagged['Ticker'].tolist())}")

    # ---------------------------------------------------------------- sectors
    sectors = fetch_sectors(df["Ticker"].tolist())
    df["Sector"] = df["Ticker"].map(sectors)
    counts = df["Sector"].value_counts()

    print("\n" + "=" * 88)
    print(" SECTOR CONCENTRATION — how many independent bets is this really?")
    print("=" * 88)
    for sec, n in counts.items():
        names = ", ".join(df.loc[df["Sector"] == sec, "Ticker"])
        bar = "#" * n
        print(f"   {sec:<26} {n:>2}  {bar:<12} {names}")

    top_share = counts.iloc[0] / len(df) * 100
    print(f"\n   Largest sector is {top_share:.0f}% of the list.")
    if top_share > 30:
        print("   That is one macro bet wearing a diversified costume. These names")
        print("   will move together, so position sizing them independently")
        print("   understates your true exposure by a wide margin.")

    out = Path(__file__).with_name("screen_diagnostics.csv")
    df.to_csv(out, index=False)
    print(f"\n   Full table written to {out.name}")


if __name__ == "__main__":
    main()
