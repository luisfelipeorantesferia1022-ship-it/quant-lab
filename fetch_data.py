"""
FETCH_DATA: download everything the research needs, once, to data/raw/.

Run this on your own PC (it needs internet). Every research script afterwards
reads only these files, so results are reproducible and the holdout lock in
quantsys.research.store can be enforced.

    py fetch_data.py                 everything (about 10-20 minutes)
    py fetch_data.py --universe-only rebuild membership/sectors without prices
    py fetch_data.py --etfs-only     just the ETF universe (1 minute)
    py fetch_data.py --retry-missing re-request tickers that came back empty

WHAT IT WRITES
    data/raw/daily/<TICKER>.csv          adjusted daily OHLCV from 2004-01-01
    data/raw/meta/sp500_snapshots.csv    dated constituent lists since 1996 (fja05680/sp500)
    data/raw/meta/wikipedia_sp500.html   the raw page, kept for provenance
    data/raw/meta/sp500_membership.csv   point-in-time membership intervals
    data/raw/meta/sp500_sectors.csv      current GICS sector per current member
    data/raw/meta/manifest.json          sha256 + rows + date range per file
    data/raw/meta/fetch_report.json      what failed and why

It downloads the FULL history including the holdout years. The lock is applied
when data is READ, not here, so nothing has to be fetched twice.

Needs:  py -m pip install yfinance lxml requests
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from quantsys.research.universe import membership_from_snapshots, parse_wikipedia  # noqa: E402

RAW = ROOT / "data" / "raw"
DAILY = RAW / "daily"
META = RAW / "meta"
START = "2004-01-01"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SNAPSHOT_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
MEMBER_SINCE = "2005-01-01"      # names that left before this never matter here

ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP",
        "XLU", "XLV", "XLY", "XLRE", "XLC", "TLT", "IEF", "GLD", "SLV", "EFA",
        "EEM", "VNQ", "HYG", "LQD", "USO"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_universe() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Membership from the fja05680/sp500 snapshot file; sectors from Wikipedia.

    Wikipedia's live article dropped its change-log table in 2026, so it can no
    longer rebuild history. It is still the source for current GICS sectors and
    a cross-check that the snapshot file's last list matches today's index.
    """
    import requests
    META.mkdir(parents=True, exist_ok=True)
    hdr = {"User-Agent": "Mozilla/5.0 (research script)"}

    print("[1/4] Fetching point-in-time S&P 500 lists (github.com/fja05680/sp500) ...")
    resp = requests.get(SNAPSHOT_URL, headers=hdr, timeout=60)
    resp.raise_for_status()
    (META / "sp500_snapshots.csv").write_text(resp.text, encoding="utf-8")
    snaps = pd.read_csv(io.StringIO(resp.text))
    membership = membership_from_snapshots(snaps)
    membership.to_csv(META / "sp500_membership.csv", index=False)

    print("      Fetching current constituents and sectors from Wikipedia ...")
    resp = requests.get(WIKI_URL, headers=hdr, timeout=30)
    resp.raise_for_status()
    (META / "wikipedia_sp500.html").write_text(resp.text, encoding="utf-8")
    current, _ = parse_wikipedia(resp.text)
    current[["ticker", "sector"]].to_csv(META / "sp500_sectors.csv", index=False)

    last = set(membership.loc[membership["end"].isna(), "ticker"])
    now = set(current["ticker"])
    relevant = membership[membership["end"].isna() | (membership["end"] >= MEMBER_SINCE)]
    tickers = sorted(set(relevant["ticker"]) | now)
    print(f"      snapshots {snaps['date'].min()} .. {snaps['date'].max()}, "
          f"{len(tickers)} tickers were members at some point since {MEMBER_SINCE}")
    if last != now:
        print(f"      note: snapshot file vs Wikipedia today differ by "
              f"{len(last ^ now)} names (recent changes): {sorted(last ^ now)[:10]}")
    return current, membership, tickers


def download(tickers: list[str], batch: int = 50) -> dict[str, str]:
    """Download in batches; returns {ticker: failure reason} for empties."""
    import yfinance as yf
    DAILY.mkdir(parents=True, exist_ok=True)
    failed = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        print(f"      batch {i // batch + 1}/{(len(tickers) - 1) // batch + 1}: "
              f"{chunk[0]} .. {chunk[-1]}")
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=START, interval="1d", auto_adjust=True,
                                  group_by="ticker", threads=True, progress=False)
                break
            except Exception as exc:                       # noqa: BLE001
                print(f"        attempt {attempt + 1} failed: {exc}")
                time.sleep(5 * (attempt + 1))
        else:
            for t in chunk:
                failed[t] = "download error"
            continue
        for t in chunk:
            try:
                df = raw[t] if len(chunk) > 1 else raw
                if isinstance(df.columns, pd.MultiIndex):
                    df = df.droplevel(0, axis=1) if t in df.columns.get_level_values(0) else df
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            except Exception:                              # noqa: BLE001
                failed[t] = "no data returned (likely delisted)"
                continue
            if df.empty:
                failed[t] = "no data returned (likely delisted)"
                continue
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
            df.index.name = "Date"
            df.to_csv(DAILY / f"{t}.csv", float_format="%.6f")
        time.sleep(1)
    return failed


def write_manifest() -> dict:
    files = {}
    for p in sorted(DAILY.glob("*.csv")):
        df = pd.read_csv(p, usecols=[0])
        files[p.stem] = {"sha256": sha256_file(p), "rows": len(df),
                         "first": str(df.iloc[0, 0])[:10] if len(df) else None,
                         "last": str(df.iloc[-1, 0])[:10] if len(df) else None}
    for name in ("sp500_snapshots.csv", "sp500_membership.csv", "sp500_sectors.csv",
                 "wikipedia_sp500.html"):
        p = META / name
        if p.exists():
            files[f"meta/{name}"] = {"sha256": sha256_file(p)}
    manifest = {"fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "start": START, "source": "yfinance auto_adjust=True", "files": files}
    (META / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etfs-only", action="store_true")
    ap.add_argument("--universe-only", action="store_true",
                    help="rebuild membership and sectors, download no prices")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download tickers that already have a file")
    ap.add_argument("--retry-missing", action="store_true",
                    help="(default behaviour) only fetch tickers without a file")
    a = ap.parse_args()

    report = {"failed": {}, "parse_error": None}
    tickers = []
    if not a.etfs_only:
        try:
            _, _, tickers = fetch_universe()
        except Exception as exc:                           # noqa: BLE001
            report["parse_error"] = repr(exc)
            print(f"   !! universe step failed: {exc!r}")
            print("   Raw downloads (if any) are saved in data/raw/meta/; "
                  "continuing with ETFs.")
    if a.universe_only:
        write_manifest()
        print("Universe rebuilt; no prices downloaded.")
        return

    want = sorted(set(tickers) | set(ETFS))
    have = {p.stem for p in DAILY.glob("*.csv")}
    if not a.refresh:
        skipped = len([t for t in want if t in have])
        want = [t for t in want if t not in have]
        if skipped:
            print(f"      {skipped} tickers already on disk, skipped (use --refresh to redo)")
    print(f"[2/4] Downloading daily bars since {START} for {len(want)} tickers ...")
    report["failed"] = download(want) if want else {}

    print("[3/4] Writing manifest ...")
    manifest = write_manifest()
    report["n_files"] = len([k for k in manifest["files"] if not k.startswith("meta/")])
    (META / "fetch_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("[4/4] Done.")
    print(f"      {report['n_files']} price files in {DAILY}")
    print(f"      {len(report['failed'])} tickers returned nothing "
          f"(mostly delisted or renamed names Yahoo no longer serves; counted, not hidden)")
    if report["parse_error"]:
        print("      Universe step failed; tell Claude and share data/raw/meta/fetch_report.json.")


if __name__ == "__main__":
    main()
