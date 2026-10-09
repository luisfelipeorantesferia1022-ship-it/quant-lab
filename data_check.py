"""
DATA_CHECK: the batch 2 data acceptance test (PREREGISTRATION_BATCH2.md).

    py data_check.py

Runs D1-D6 and F1 on data/sharadar and writes research_log/data_check_batch2.json.
Every batch 2 test script refuses to run unless that file says PASS for the
exact data fingerprint on disk. A failure is fixed in the plumbing or by
changing vendor, never by changing a hypothesis or a threshold.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from quantsys.research import PriceStore  # noqa: E402

SHARADAR = ROOT / "data" / "sharadar"
YAHOO = ROOT / "data" / "raw"
RESULT = ROOT / "research_log" / "data_check_batch2.json"
WIN = (pd.Timestamp("2006-01-01"), pd.Timestamp("2024-12-31"))
ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP",
        "XLU", "XLV", "XLY", "XLRE", "XLC", "TLT", "IEF", "GLD", "SLV", "EFA",
        "EEM", "VNQ", "HYG", "LQD", "USO"]
PERF_DELIST = ("bankrupt", "liquidat", "regulatory")


def check(sh_dir: Path = SHARADAR, yh_dir: Path = YAHOO, write: bool = True) -> dict:
    sh = PriceStore("holdout", data_dir=sh_dir)          # read everything; this is a data test
    yh = PriceStore("holdout", data_dir=yh_dir)
    mem = sh.membership()
    names = sorted(set(mem["ticker"]))
    have = set(sh.available())
    idx = pd.bdate_range(*WIN)
    mask = sh.members_mask(idx, names)
    close = pd.DataFrame({t: sh.load(t)["Close"] for t in names if t in have}).reindex(idx)
    res = {}

    # D1 coverage: member-days with a price (a holiday has no price for anyone: excluded)
    trading = close.notna().any(axis=1)
    m = mask.loc[trading]
    priced = close.loc[trading].reindex(columns=m.columns).notna()
    d1 = float((m & priced).values.sum() / m.values.sum())
    res["D1_coverage"] = {"value": d1, "threshold": 0.97, "pass": d1 >= 0.97}

    # D2 failures present
    tk = pd.read_csv(sh_dir / "meta" / "tickers.csv", parse_dates=["lastpricedate"])
    dead = tk[(tk["isdelisted"].astype(str).str.upper().str[0] == "Y") & tk["ticker"].isin(names)]
    ok_tail, n_dead = 0, 0
    for r in dead.itertuples():
        if r.ticker not in have or pd.isna(r.lastpricedate) or r.lastpricedate < WIN[0]:
            continue
        n_dead += 1
        last = sh.load(r.ticker).index.max()
        ok_tail += int((r.lastpricedate - last).days <= 14)
    tail = ok_tail / n_dead if n_dead else float("nan")

    def final_price(pattern):
        hit = tk[tk["name"].astype(str).str.upper().str.contains(pattern, regex=False)]
        for t in hit["ticker"]:
            if t in have:
                d = sh.load(t)
                raw = d["Close"].iloc[-1]
                return t, float(raw)
        return None, None
    leh = final_price("LEHMAN BROTHERS")
    wamu = final_price("WASHINGTON MUTUAL")
    named_ok = all(p is not None and p < 1.0 for _, p in (leh, wamu))
    res["D2_failures_present"] = {"tail_ok_share": tail, "n_delisted": n_dead,
                                  "lehman": leh, "washington_mutual": wamu,
                                  "threshold": 0.90, "pass": bool(tail >= 0.90 and named_ok)}

    # D3 agreement with Yahoo on overlapping names
    cors = []
    for t in close.columns:
        y = yh.load(t.replace(".", "-"))
        if y is None:
            continue
        a = close[t].loc["2010":"2024"].pct_change(fill_method=None)
        b = y["Close"].reindex(a.index).pct_change(fill_method=None)
        ok = a.notna() & b.notna()
        if ok.sum() > 500:
            cors.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
    med = float(np.median(cors)) if cors else float("nan")
    res["D3_yahoo_agreement"] = {"median_corr": med, "n": len(cors),
                                 "p05": float(np.percentile(cors, 5)) if cors else None,
                                 "threshold": 0.99, "pass": bool(med >= 0.99)}

    # D4 hygiene
    dup = nonpos = big = rows = 0
    for t in have:
        d = pd.read_csv(sh_dir / "daily" / f"{t}.csv", index_col=0, parse_dates=True)
        rows += len(d)
        dup += int(d.index.duplicated().sum())
        nonpos += int((d["Close"] <= 0).sum())
        r = d["Close"].pct_change(fill_method=None).abs()
        big += int((r > 0.5).sum())
    res["D4_hygiene"] = {"rows": rows, "duplicates": dup, "nonpositive": nonpos,
                         "moves_over_50pct": big, "share": big / rows if rows else None,
                         "pass": bool(dup == 0 and nonpos == 0 and rows and big / rows < 0.001)}

    # D5 membership counts
    cnt = mask.loc[trading].sum(axis=1)
    inside = float(((cnt >= 480) & (cnt <= 510)).mean())
    res["D5_membership"] = {"share_days_480_510": inside, "min": int(cnt.min()),
                            "max": int(cnt.max()), "threshold": 0.99, "pass": inside >= 0.99}

    # D6 ETFs vs Yahoo
    etf = {}
    for t in ETFS:
        a, b = sh.load(t), yh.load(t)
        if a is None or b is None:
            continue
        ra = a["Close"].pct_change(fill_method=None)
        rb = b["Close"].reindex(ra.index).pct_change(fill_method=None)
        ok = ra.notna() & rb.notna()
        if ok.sum() > 250:
            etf[t] = float(np.corrcoef(ra[ok], rb[ok])[0, 1])
    res["D6_etfs"] = {"corr": etf, "min": min(etf.values()) if etf else None,
                      "threshold": 0.999, "pass": bool(etf) and min(etf.values()) >= 0.999}

    # F1 fundamentals coverage for non-financial member-months
    sf1 = pd.read_csv(sh_dir / "meta" / "sf1_art.csv", parse_dates=["datekey"])
    sf1 = sf1[(sf1["assets"] > 0) & sf1["gp"].notna()].sort_values("datekey")
    sec = sh.sectors()
    month_ends = close.index.to_series().groupby(close.index.to_period("M")).max()
    hit = tot = 0
    for d in month_ends:
        members = [t for t in mask.columns[mask.loc[d].to_numpy()]
                   if str(sec.get(t, "")) != "Financial Services"]
        known = sf1[sf1["datekey"] <= d - pd.Timedelta(days=1)]
        known = known[known["datekey"] >= d - pd.Timedelta(days=460)]
        have_f = set(known["ticker"])
        tot += len(members)
        hit += sum(t in have_f for t in members)
    f1 = hit / tot if tot else float("nan")
    res["F1_fundamentals"] = {"value": f1, "threshold": 0.90, "pass": f1 >= 0.90}

    res["PASS"] = all(v["pass"] for k, v in res.items() if isinstance(v, dict))
    # Amendment B2: D6 concerns ETF prices only, which no stock hypothesis uses.
    # Stock tests need D1-D5 and F1; ETF tests (H7, H9) must instead pass on BOTH
    # the Yahoo and the Sharadar ETF series, so a D6 failure cannot flatter them.
    res["PASS_STOCKS"] = all(res[k]["pass"] for k in
                             ("D1_coverage", "D2_failures_present", "D3_yahoo_agreement",
                              "D4_hygiene", "D5_membership", "F1_fundamentals"))
    res["ETF_RULE"] = ("D6 passed" if res["D6_etfs"]["pass"] else
                       "D6 failed: ETF hypotheses must pass on both ETF sources (B2)")
    res["fingerprint"] = sh.fingerprint()
    res["at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if write:
        RESULT.parent.mkdir(exist_ok=True)
        RESULT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def require_pass(sh_dir: Path = SHARADAR) -> None:
    """Called by every batch 2 stock script before it touches the data."""
    if not RESULT.exists():
        raise SystemExit("Data check has not been run. Run: py data_check.py")
    r = json.loads(RESULT.read_text())
    fp = PriceStore("holdout", data_dir=sh_dir).fingerprint()
    if r.get("fingerprint") != fp:
        raise SystemExit("Data on disk changed since the data check. Run: py data_check.py")
    if not r.get("PASS_STOCKS", r.get("PASS")):
        raise SystemExit("Data check FAILED for stock data; batch 2 stock tests are blocked. "
                         f"See {RESULT.relative_to(ROOT)}")


def main() -> None:
    r = check()
    for k, v in r.items():
        if isinstance(v, dict):
            mark = "PASS" if v["pass"] else "FAIL"
            brief = {kk: vv for kk, vv in v.items() if kk not in ("corr", "pass")}
            print(f"  [{mark}] {k}: {brief}")
    print(f"\nDATA CHECK: {'PASS' if r['PASS'] else 'FAIL'}  (written to {RESULT.relative_to(ROOT)})")
    print(f"   stock data (D1-D5, F1): {'PASS' if r['PASS_STOCKS'] else 'FAIL'}")
    print(f"   ETF data: {r['ETF_RULE']}")


if __name__ == "__main__":
    main()
