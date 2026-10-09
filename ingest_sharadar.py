"""
INGEST_SHARADAR: turn Sharadar bulk downloads into the lab's on-disk layout.

    py ingest_sharadar.py              reads data/sharadar/bulk/, writes data/sharadar/

Input: the Full History bulk files for tickers, actions, sp500, stocks, funds
and fundamentals, as downloaded (zip, gz or plain csv; the table name must
appear in the file name). Older names SEP / SFP / SF1 are also accepted.
The stocks file is close to 1 GB compressed, so this runs on your PC, not in
the cloud workspace; expect several minutes.

Output (same layout PriceStore already reads, so every tool works unchanged):
    data/sharadar/daily/<TICKER>.csv        Date, Open, High, Low, Close, Volume
                                            Close = closeadj (splits, dividends,
                                            spinoffs), OHLC scaled to match
    data/sharadar/meta/sp500_membership.csv ticker, start, end
    data/sharadar/meta/sp500_sectors.csv    ticker, sector  (incl. delisted names)
    data/sharadar/meta/tickers.csv          identity table (permaticker, dates, ...)
    data/sharadar/meta/actions.csv          delistings, ticker changes, ...
    data/sharadar/meta/sf1_art.csv          as-reported TTM fundamentals + datekey
    data/sharadar/meta/manifest.json        sha256 of every input and output

Only names that were S&P 500 members at some point since 2004, plus the 25
ETFs, are written: that is the whole research universe, and it keeps the
output small. Sharadar's licence is personal use, so data/sharadar is
git-ignored and must never be published.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from quantsys.research.universe import reconstruct_membership  # noqa: E402

BULK = ROOT / "data" / "sharadar" / "bulk"
OUT = ROOT / "data" / "sharadar"
DAILY, META = OUT / "daily", OUT / "meta"
SINCE = pd.Timestamp("2004-01-01")
ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP",
        "XLU", "XLV", "XLY", "XLRE", "XLC", "TLT", "IEF", "GLD", "SLV", "EFA",
        "EEM", "VNQ", "HYG", "LQD", "USO"]
SF1_KEEP = ["ticker", "dimension", "calendardate", "datekey", "reportperiod",
            "revenue", "cor", "gp", "assets", "equity", "netinc"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


ALIASES = {  # table -> names Sharadar has used for it (bulk page, older Nasdaq Data Link)
    "TICKERS": ["tickers"], "ACTIONS": ["actions"], "SP500": ["sp500"],
    "SEP": ["stocks", "sep"], "SFP": ["funds", "sfp"], "SF1": ["fundamentals", "sf1"],
}


def find(table: str) -> Path:
    """The bulk file for a table. Matches whole name tokens, so 'tickers' does
    not match 'holdings_ticker' and 'fundamentals' does not match 'daily'.
    If several match (5 Years / 10 Years / Full History), prefer 'full'."""
    import re
    hits = []
    for p in BULK.iterdir() if BULK.exists() else []:
        if p.name.lower() == "readme.txt":
            continue
        tokens = set(re.split(r"[^a-z0-9]+", p.name.lower()))
        if any(a in tokens for a in ALIASES[table]):
            hits.append(p)
    if not hits:
        raise SystemExit(f"No bulk file for {table} ({'/'.join(ALIASES[table])}) in {BULK}. "
                         f"Files there: {[p.name for p in BULK.iterdir()] if BULK.exists() else 'folder missing'}")
    if len(hits) > 1:
        full = [p for p in hits if "full" in p.name.lower()]
        hits = full or sorted(hits, key=lambda p: p.stat().st_size, reverse=True)
        print(f"   note: several files match {table}; using {hits[0].name}")
    return hits[0]


def require_columns(df: pd.DataFrame, table: str, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{table}: expected columns {missing} not found. Columns present: "
                         f"{list(df.columns)}. Send this message to Claude.")


def open_csv(p: Path):
    """A text stream for zip / gz / csv."""
    if p.suffix.lower() == ".zip":
        z = zipfile.ZipFile(p)
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return io.TextIOWrapper(z.open(name), encoding="utf-8")
    if p.suffix.lower() == ".gz":
        return io.TextIOWrapper(gzip.open(p), encoding="utf-8")
    return open(p, encoding="utf-8")


def read_table(table: str, **kw) -> pd.DataFrame:
    with open_csv(find(table)) as fh:
        df = pd.read_csv(fh, **kw)
    df.columns = [c.lower() for c in df.columns]
    return df


def main() -> None:
    import argparse
    global BULK
    ap = argparse.ArgumentParser()
    ap.add_argument("--bulk", help="folder holding the bulk files (default data/sharadar/bulk)")
    a = ap.parse_args()
    if a.bulk:
        BULK = Path(a.bulk)
    DAILY.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    inputs = {t: find(t) for t in ("TICKERS", "ACTIONS", "SP500", "SEP", "SFP", "SF1")}
    print("Bulk files:")
    for t, p in inputs.items():
        print(f"   {t:8} {p.name}  ({p.stat().st_size / 1e6:,.1f} MB)")

    # ------------------------------------------------------------- SP500
    print("[1/6] S&P 500 membership ...")
    sp = read_table("SP500")
    require_columns(sp, "sp500", ["date", "action", "ticker"])
    sp["date"] = pd.to_datetime(sp["date"])
    print(f"      actions seen: {sp['action'].value_counts().to_dict()}")
    current = sorted(set(sp.loc[sp["action"].str.lower() == "current", "ticker"]))
    ch = sp[sp["action"].str.lower().isin(["added", "removed"])]
    changes = pd.DataFrame({
        "date": ch["date"],
        "added": np.where(ch["action"].str.lower() == "added", ch["ticker"], ""),
        "removed": np.where(ch["action"].str.lower() == "removed", ch["ticker"], ""),
    })
    membership = reconstruct_membership(current, changes, since="1957-01-01")
    membership.to_csv(META / "sp500_membership.csv", index=False)
    hist = sp[sp["action"].str.lower() == "historical"]
    if len(hist):
        # Cross-check: the table also lists members on past dates ('historical').
        from quantsys.research.universe import members_on
        dates = sorted(hist["date"].unique())
        sample = dates[:: max(1, len(dates) // 40)]
        agree = []
        for d in sample:
            listed = set(hist.loc[hist["date"] == d, "ticker"])
            rebuilt = members_on(membership, d)
            agree.append(len(listed & rebuilt) / max(len(listed | rebuilt), 1))
        print(f"      cross-check vs {len(dates)} 'historical' snapshot dates "
              f"({pd.Timestamp(dates[0]).date()}..{pd.Timestamp(dates[-1]).date()}): "
              f"median overlap {np.median(agree):.1%}, worst {min(agree):.1%}")
    relevant = membership[membership["end"].isna() | (membership["end"] >= SINCE)]
    universe = set(relevant["ticker"])
    print(f"      {len(current)} current members, {len(changes)} changes, "
          f"{len(universe)} tickers were members at some point since {SINCE.date()}")

    # ----------------------------------------------------------- TICKERS
    print("[2/6] Tickers ...")
    tk = read_table("TICKERS")
    require_columns(tk, "tickers", ["ticker", "isdelisted", "name", "sector", "lastpricedate"])
    if "table" in tk.columns:
        tk = tk[tk["table"].isin(["SEP", "SFP", "SF1"])]
    tk = tk.drop_duplicates(subset=["ticker"], keep="first")
    keep = [c for c in ["permaticker", "ticker", "name", "exchange", "isdelisted", "category",
                        "sector", "industry", "firstpricedate", "lastpricedate"] if c in tk.columns]
    tk[keep].to_csv(META / "tickers.csv", index=False)
    sectors = tk[tk["ticker"].isin(universe)][["ticker", "sector"]]
    sectors.to_csv(META / "sp500_sectors.csv", index=False)
    missing_id = sorted(universe - set(tk["ticker"]))
    print(f"      {len(tk)} tickers; {len(missing_id)} S&P 500 tickers not in TICKERS"
          f"{': ' + ', '.join(missing_id[:10]) if missing_id else ''}")

    # ----------------------------------------------------------- ACTIONS
    print("[3/6] Corporate actions ...")
    ac = read_table("ACTIONS")
    require_columns(ac, "actions", ["date", "action", "ticker"])
    ac["date"] = pd.to_datetime(ac["date"])
    ac = ac[ac["ticker"].isin(universe | set(ETFS)) | ac.get("contraticker", pd.Series(dtype=str)).isin(universe)]
    ac.to_csv(META / "actions.csv", index=False)
    print(f"      {len(ac)} rows for the universe; types: "
          f"{ac['action'].value_counts().head(12).to_dict()}")

    # --------------------------------------------------------- SEP / SFP
    def prices(table: str, wanted: set[str]) -> int:
        n_written, buf = 0, {}
        cols = ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj"]
        with open_csv(inputs[table]) as fh:
            for chunk in pd.read_csv(fh, chunksize=2_000_000):
                chunk.columns = [c.lower() for c in chunk.columns]
                require_columns(chunk, table, cols)
                chunk = chunk[chunk["ticker"].isin(wanted)][cols]
                for t, g in chunk.groupby("ticker"):
                    buf.setdefault(t, []).append(g)
        for t, parts in buf.items():
            g = pd.concat(parts)
            g["date"] = pd.to_datetime(g["date"])
            g = g.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            f = (g["closeadj"] / g["close"]).replace([np.inf, -np.inf], np.nan)
            out = pd.DataFrame({
                "Open": g["open"] * f, "High": g["high"] * f, "Low": g["low"] * f,
                "Close": g["closeadj"], "Volume": g["volume"]}).set_index(g["date"])
            out.index.name = "Date"
            out.to_csv(DAILY / f"{t.replace('/', '_')}.csv", float_format="%.6f")
            n_written += 1
        return n_written

    print("[4/6] Stock prices (SEP), this is the slow step ...")
    n_sep = prices("SEP", universe)
    print(f"      {n_sep} stock files written")
    print("[5/6] Fund prices (SFP) for the 25 ETFs ...")
    n_sfp = prices("SFP", set(ETFS))
    print(f"      {n_sfp} ETF files written")

    # --------------------------------------------------------------- SF1
    print("[6/6] Fundamentals (SF1, as-reported trailing twelve months) ...")
    rows = []
    with open_csv(inputs["SF1"]) as fh:
        for chunk in pd.read_csv(fh, chunksize=500_000, low_memory=False):
            chunk.columns = [c.lower() for c in chunk.columns]
            if "datekey" not in chunk.columns and "date" in chunk.columns:
                # The bulk file names the SEC filing date 'date'; older Nasdaq Data
                # Link docs call it 'datekey'. Same field (AAPL's quarter ending
                # 1993-12-31 carries 1994-01-26, its filing date).
                chunk = chunk.rename(columns={"date": "datekey"})
            require_columns(chunk, "fundamentals", ["ticker", "dimension", "datekey", "gp", "assets"])
            chunk = chunk[(chunk["dimension"] == "ART") & chunk["ticker"].isin(universe)]
            rows.append(chunk[[c for c in SF1_KEEP if c in chunk.columns]])
    sf1 = pd.concat(rows)
    sf1.to_csv(META / "sf1_art.csv", index=False)
    print(f"      {len(sf1)} ART rows for {sf1['ticker'].nunique()} tickers")

    manifest = {
        "ingested_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "inputs": {t: {"file": p.name, "sha256": sha256(p)} for t, p in inputs.items()},
        "files": {p.stem: {"sha256": sha256(p)} for p in sorted(DAILY.glob("*.csv"))},
        "meta": {p.name: {"sha256": sha256(p)} for p in sorted(META.glob("*.csv"))},
    }
    (META / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("Done. Next: py data_check.py")


if __name__ == "__main__":
    main()
