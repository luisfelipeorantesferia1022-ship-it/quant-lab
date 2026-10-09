"""
Data acceptance check for H10 (PREREGISTRATION_ICT.md, "Data acceptance check").
Must pass before any H10 research run. Computes nothing about the strategy.

    I1 coverage    >= 99% of RTH minutes (09:30-15:59 ET) have a bar, research window
    I2 hygiene     no duplicate minutes per contract, prices > 0 and on the 0.25 grid,
                   high >= max(open, close), low <= min(open, close)
    I3 agreement   RTH return correlates >= 0.98 with SPY (ES) / QQQ (NQ) open-to-close
    I4 rolls       3 to 6 contract changes per instrument per calendar year

Amendment I-A1: days Databento flags as degraded (and the day after) are
excluded from I1, I3 and I4 and counted. I2 runs on every bar.
Amendment I-A2: full sessions with no RTH bars at all (vendor gaps) and the
session after are excluded from the strategy samples. I1 is computed before
this exclusion, so a gap still counts against coverage.

Writes research_log/data_check_h10.json and processed per-instrument bars to
data/intraday/processed/<INST>_research.parquet (git-ignored, vendor licence).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from quantsys.intraday.data import (  # noqa: E402
    INSTRUMENTS, TICK, contract_by_day, day_bars, degraded_trading_days,
    full_sessions, intraday_dir, load_bars, prev_day_bars,
)

CAL = ("2010-06-07", "2010-12-31")
RES = ("2011-01-03", "2024-12-31")
PROXY = {"ES": "SPY", "NQ": "QQQ"}


def minute_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def main() -> int:
    d = intraday_dir(ROOT)
    out_dir = d / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions_all = full_sessions(CAL[0], RES[1])
    flagged, excluded = degraded_trading_days(sessions_all, d / "conditions_research.json")
    res_sessions = sessions_all[(sessions_all >= RES[0]) & (sessions_all <= RES[1])]
    res_excl = sorted(x for x in excluded if RES[0] <= str(x.date()) <= RES[1])
    res_days = pd.DatetimeIndex([x for x in res_sessions if x not in excluded])

    report = {
        "registered_in": "PREREGISTRATION_ICT.md",
        "windows": {"calibration": CAL, "research": RES},
        "sessions": {
            "full_sessions_research": int(len(res_sessions)),
            "excluded_degraded_research": int(len(res_excl)),
            "excluded_pct": round(100 * len(res_excl) / len(res_sessions), 2),
            "excluded_days": [str(x.date()) for x in res_excl],
            "limitation_flag_over_2pct": len(res_excl) / len(res_sessions) > 0.02,
        },
        "instruments": {},
    }

    all_pass = True
    stash: dict = {}
    for inst in INSTRUMENTS:
        bars = load_bars(inst, root=ROOT)
        r: dict = {"n_bars": int(len(bars)), "dupes_dropped_between_v0_v1": bars.attrs["n_dupes_dropped"]}

        # ---------------- I2 hygiene, every bar
        px = bars[["open", "high", "low", "close"]].to_numpy()
        dup = int(bars.duplicated(["ts_et", "instrument_id"]).sum())
        nonpos = int((px <= 0).any(axis=1).sum())
        off_grid = int((np.abs(px / TICK - np.round(px / TICK)) > 1e-6).any(axis=1).sum())
        bad_hi = int((bars["high"] < bars[["open", "close"]].max(axis=1) - 1e-9).sum())
        bad_lo = int((bars["low"] > bars[["open", "close"]].min(axis=1) + 1e-9).sum())
        i2 = dict(duplicate_minutes=dup, non_positive=nonpos, off_tick_grid=off_grid,
                  high_below_open_close=bad_hi, low_above_open_close=bad_lo)
        i2["pass"] = all(v == 0 for v in i2.values())
        r["I2"] = i2

        # ---------------- contract per day, day bars
        contract = contract_by_day(bars)
        db_ = day_bars(bars, contract)
        mod = minute_of_day(db_["ts_et"])
        rth = db_[(mod >= 570) & (mod < 960)]

        # ---------------- I1 coverage, research days
        cnt = rth.groupby("trading_day").size().reindex(res_days, fill_value=0)
        cov = cnt.clip(upper=390) / 390.0
        r["I1"] = {
            "days": int(len(res_days)),
            "coverage_mean": round(float(cov.mean()), 5),
            "days_below_99pct": int((cov < 0.99).sum()),
            "days_below_90pct": int((cov < 0.90).sum()),
            "days_with_no_rth_bars": int((cnt == 0).sum()),
            "worst_days": {str(k.date()): round(float(v), 3) for k, v in cov.nsmallest(5).items()},
            "pass": bool(cov.mean() >= 0.99),
        }
        # calibration coverage, reported only
        cal_days = pd.DatetimeIndex([x for x in sessions_all if CAL[0] <= str(x.date()) <= CAL[1]
                                     and x not in excluded])
        ccnt = rth.groupby("trading_day").size().reindex(cal_days, fill_value=0)
        r["calibration_coverage_mean"] = round(float((ccnt.clip(upper=390) / 390).mean()), 5)

        # ---------------- I3 agreement with the ETF, research days
        g = rth.sort_values("ts_et").groupby("trading_day")
        o = g["open"].first()
        first_min = g["ts_et"].first().pipe(minute_of_day)
        c = g["close"].last()
        last_min = g["ts_et"].last().pipe(minute_of_day)
        ok = (first_min == 570) & (last_min == 959)
        fut = (c / o - 1)[ok].reindex(res_days).dropna()
        etf = pd.read_csv(ROOT / "data" / "sharadar" / "daily" / f"{PROXY[inst]}.csv",
                          index_col=0, parse_dates=True)
        etf_r = (etf["Close"] / etf["Open"] - 1).rename("etf")
        j = pd.concat([fut.rename("fut"), etf_r], axis=1, join="inner").dropna()
        corr = float(j["fut"].corr(j["etf"]))
        r["I3"] = {"proxy": PROXY[inst], "days": int(len(j)), "corr": round(corr, 5),
                   "pass": bool(corr >= 0.98)}

        # ---------------- I4 rolls per calendar year, research days
        cr = contract.reindex(res_days).dropna()
        changes = (cr != cr.shift()).iloc[1:]
        per_year = changes.groupby(changes.index.year).sum().astype(int)
        r["I4"] = {"changes_per_year": {int(k): int(v) for k, v in per_year.items()},
                   "pass": bool(per_year.between(3, 6).all())}

        # ---------------- diagnostics (not gates): previous-day bars for the contract
        pdb = prev_day_bars(bars, contract, sessions_all)
        have_prev = pdb.groupby("for_day").size().reindex(res_days, fill_value=0)
        r["diag_prevday_bars_present_pct"] = round(100 * float((have_prev > 0).mean()), 3)
        r["diag_prevday_bars_median"] = int(have_prev.median())
        r["diag_days_using_v1_bars_in_rth"] = int((~rth["in_v0"]).groupby(rth["trading_day"]).any()
                                                   .reindex(res_days, fill_value=False).sum())

        r["pass"] = all(r[k]["pass"] for k in ("I1", "I2", "I3", "I4"))
        all_pass &= r["pass"]
        report["instruments"][inst] = r

        stash[inst] = (db_, pdb, set(rth["trading_day"].unique()))

    # Amendment I-A2: a full session with no RTH bars in either instrument is a
    # vendor gap. It and the session after it are excluded, like I-A1 days.
    # I1 above is computed BEFORE this exclusion, so coverage is not flattered.
    cal_res = [x for x in sessions_all if x not in excluded]
    gaps = sorted({x for x in cal_res for inst in INSTRUMENTS if x not in stash[inst][2]})
    pos = {x: i for i, x in enumerate(sessions_all)}
    final = set(excluded) | set(gaps) | {sessions_all[pos[g] + 1] for g in gaps if pos[g] + 1 < len(sessions_all)}
    res_final = [x for x in final if RES[0] <= str(x.date()) <= RES[1]]
    report["sessions"]["vendor_gap_days"] = [str(x.date()) for x in gaps]
    report["sessions"]["excluded_total_research"] = len(res_final)
    report["sessions"]["excluded_total_pct"] = round(100 * len(res_final) / len(res_sessions), 2)
    report["sessions"]["excluded_final"] = sorted(str(x.date()) for x in final)
    report["sessions"]["limitation_flag_over_2pct"] = len(res_final) / len(res_sessions) > 0.02

    # processed bars: calibration + research, chosen contract per day plus the
    # previous-day bars of that contract (for PDH/PDL), excluded days marked.
    for inst, (db_, pdb, _) in stash.items():
        keep = db_.assign(excluded=db_["trading_day"].isin(final),
                          full_session=db_["trading_day"].isin(sessions_all))
        keep.to_parquet(out_dir / f"{inst}_research.parquet", index=False)
        pdb.to_parquet(out_dir / f"{inst}_research_prevday.parquet", index=False)

    report["pass"] = bool(all_pass)
    (ROOT / "research_log").mkdir(exist_ok=True)
    (ROOT / "research_log" / "data_check_h10.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=1))
    ss = report["sessions"]
    print("vendor gap days:", ss["vendor_gap_days"])
    print(f"excluded research days: {ss['excluded_degraded_research']} degraded (I-A1), "
          f"{ss['excluded_total_research']} total with gaps (I-A2) = {ss['excluded_total_pct']}%")
    print("OVERALL:", "PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
