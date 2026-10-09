"""
Download ES and NQ 1-minute bars from Databento for hypothesis H10
(PREREGISTRATION_ICT.md).

SAFE BY DEFAULT
    py fetch_intraday.py                 prints the exact cost, downloads nothing
    py fetch_intraday.py --download --max-usd 20
                                         downloads only if the quoted cost is
                                         at or below --max-usd

The API key is read from the DATABENTO_API_KEY environment variable by the
databento client. This script never prints, logs or stores it. Do not put the
key in any file in this folder: OneDrive syncs it and git could commit it.

HOLDOUT LOCK
    Research and calibration data end on 2024-12-31. Holdout dates
    (2025-01-01 to 2026-09-30) are refused unless --holdout is given, and
    --holdout is refused unless the trial ledger shows an H10 variant that
    PASSED research. The holdout is downloaded once, for the one look.

SYMBOLS
    ES.v.0 / NQ.v.0 are each day's volume leader (by the previous day's volume).
    ES.v.1 / NQ.v.1 are the runners-up. Both are needed: on a roll day the new
    leader's previous-day bars (for PDH/PDL) were in v.1 the day before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "intraday"

DATASET = "GLBX.MDP3"
SCHEMA = "ohlcv-1m"
SYMBOLS = ["ES.v.0", "ES.v.1", "NQ.v.0", "NQ.v.1"]
STYPE_IN = "continuous"

RESEARCH = ("2010-06-06", "2025-01-01")   # calibration + research; end is exclusive
HOLDOUT = ("2025-01-01", "2026-10-01")


def holdout_allowed() -> bool:
    ledger = ROOT / "research_log" / "trials.jsonl"
    if not ledger.exists():
        return False
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("hypothesis") == "H10" and r.get("phase") == "research"
                and r.get("verdict") == "PASS" and not r.get("exploratory")):
            return True
    return False


def with_retries(fn, what: str, tries: int = 5):
    """Retry Databento server errors (5xx, timeouts) with backoff. Client errors
    such as a bad key or bad request are not retried."""
    import time
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            name = type(e).__name__
            status = getattr(e, "http_status", None)
            transient = name == "BentoServerError" or (isinstance(status, int) and status >= 500) \
                or "timed out" in str(e).lower() or "timeout" in name.lower()
            if not transient or attempt == tries:
                raise
            wait = 10 * attempt
            print(f"  {what}: server error ({str(e)[:60]}), retry {attempt}/{tries - 1} in {wait}s")
            time.sleep(wait)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="actually download (default: cost only)")
    ap.add_argument("--max-usd", type=float, default=None, help="refuse to download if the quote exceeds this")
    ap.add_argument("--holdout", action="store_true", help="the one holdout download (needs an H10 research PASS)")
    ap.add_argument("--conditions", action="store_true",
                    help="save Databento's per-day data-quality flags (free metadata call)")
    args = ap.parse_args()

    try:
        import databento as db
    except ImportError:
        print("Install the client first:  py -m pip install databento")
        return 1

    if args.holdout and not holdout_allowed():
        print("REFUSED: no H10 variant has passed research, so the holdout stays locked.")
        return 2
    start, end = HOLDOUT if args.holdout else RESEARCH

    client = db.Historical()  # reads DATABENTO_API_KEY; raises if missing

    if args.conditions:
        rows = with_retries(lambda: client.metadata.get_dataset_condition(
            dataset=DATASET, start_date=start, end_date=end), "conditions")
        OUT.mkdir(parents=True, exist_ok=True)
        tag = "holdout" if args.holdout else "research"
        path = OUT / f"conditions_{tag}.json"
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        bad = [r for r in rows if r.get("condition") != "available"]
        print(f"{len(rows)} days checked, {len(bad)} not 'available'. Saved to {path}")
        for r in bad[:40]:
            print(f"  {r['date']}  {r['condition']}")
        if len(bad) > 40:
            print(f"  ... and {len(bad) - 40} more (see the file)")
        return 0

    req = dict(dataset=DATASET, symbols=SYMBOLS, stype_in=STYPE_IN, schema=SCHEMA, start=start, end=end)

    total_usd, total_bytes, per = 0.0, 0, {}
    for sym in SYMBOLS:
        q = dict(req, symbols=[sym])
        usd = float(with_retries(lambda: client.metadata.get_cost(**q), f"cost {sym}"))
        size = int(with_retries(lambda: client.metadata.get_billable_size(**q), f"size {sym}"))
        per[sym] = (usd, size)
        total_usd += usd
        total_bytes += size

    print(f"{DATASET} {SCHEMA}, {start} to {end} (end exclusive)")
    for sym, (usd, size) in per.items():
        print(f"  {sym:8s}  {size / 1e9:6.3f} GB   ${usd:8.2f}")
    print(f"  TOTAL     {total_bytes / 1e9:6.3f} GB   ${total_usd:8.2f}")
    print("Your free credit is applied by Databento at billing; check the balance on the Billing page.")

    if not args.download:
        print("\nCost check only. Nothing was downloaded or charged.")
        return 0
    if args.max_usd is None or total_usd > args.max_usd:
        print(f"\nREFUSED: quote ${total_usd:.2f} is above --max-usd ({args.max_usd}). Nothing downloaded.")
        return 3

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "holdout" if args.holdout else "research"
    manifest = {"dataset": DATASET, "schema": SCHEMA, "stype_in": STYPE_IN, "start": start,
                "end": end, "quoted_usd": round(total_usd, 2), "files": {}}
    for sym in SYMBOLS:
        path = OUT / f"{sym.replace('.', '_')}_{SCHEMA}_{tag}.dbn.zst"
        part = path.with_name(path.name + ".part")
        if path.exists():
            print(f"  {path.name} already complete, skipping")
        else:
            # Download to .part and rename only when finished, so an interrupted
            # download can never be mistaken for a complete file.
            print(f"  downloading {sym} ...")
            if part.exists():
                part.unlink()
            # Not auto-retried: a download is billed, so a repeat should be a
            # deliberate rerun. Completed files are skipped on the rerun.
            try:
                client.timeseries.get_range(**dict(req, symbols=[sym]), path=str(part))
            except Exception as e:  # noqa: BLE001
                print(f"\n  download of {sym} failed: {type(e).__name__}: {str(e)[:120]}")
                print("  Completed files are kept. Check Data usage on Databento, then rerun the same command.")
                return 4
            part.replace(path)
        manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    (OUT / f"manifest_{tag}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\nDone. Files and checksums in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
