"""
H10 research run (PREREGISTRATION_ICT.md). Two ledger trials: H10.a, H10.b.

Each variant runs on NQ and on ES (micro costs). Each instrument is scored by
the standard harness (Experiment.score: clustered t by week, DSR at the ESS
against the hurdle from every research trial on the ledger, concentration by
calendar month). Per the B2 rule, ONE ledger row per variant is written,
carrying the instrument with the lower DSR, and the verdict is PASS only if
both instruments pass.

    py hypotheses/h10_research.py --dry-run     synthetic data, throwaway ledger
    py hypotheses/h10_research.py               the real run (writes 2 rows)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from h10_run import registered, run_days                                  # noqa: E402
from quantsys.intraday.data import contract_by_day, full_sessions, load_bars  # noqa: E402
from quantsys.research import Events, Experiment, TrialLedger, report      # noqa: E402

RES = ("2011-01-03", "2024-12-31")
INSTRUMENTS = ("NQ", "ES")


def fingerprint() -> str:
    h = hashlib.sha256()
    for f in ("data/intraday/manifest_research.json", "data/intraday/conditions_research.json",
              "research_log/data_check_h10.json"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def events_from(trades: pd.DataFrame) -> Events:
    day = pd.DatetimeIndex(trades["day"])
    t0 = day + pd.to_timedelta(trades["entry_min"].to_numpy(), unit="min")
    t1 = (day + pd.to_timedelta(trades["exit_min"].to_numpy(), unit="min")).to_numpy()
    idx = pd.DatetimeIndex(t0)
    return Events(
        ret=pd.Series(0.01 * trades["gross_R"].to_numpy(), index=idx),
        t1=pd.Series(t1, index=idx),
        bench=pd.Series(0.0, index=idx),
        cost=pd.Series(0.01 * trades["cost_R"].to_numpy(), index=idx),
        group=pd.Series(pd.DatetimeIndex(trades["day"]).strftime("%Y-%m"), index=idx),
        side=pd.Series(1.0, index=idx),
    )


def diagnostics(tr: pd.DataFrame, placebo: pd.DataFrame, sens: dict) -> dict:
    if tr.empty:
        return {"trades": 0}
    yr = pd.DatetimeIndex(tr["day"]).year
    out = {
        "trades": int(len(tr)),
        "trades_per_year": {int(k): int(v) for k, v in tr.groupby(yr).size().items()},
        "win_rate": round(float((tr.net_R > 0).mean()), 4),
        "mean_net_R": round(float(tr.net_R.mean()), 4),
        "median_net_R": round(float(tr.net_R.median()), 4),
        "mean_gross_R": round(float(tr.gross_R.mean()), 4),
        "mean_cost_R": round(float(tr.cost_R.mean()), 4),
        "median_risk_pts": round(float(tr.risk_pts.median()), 3),
        "exit_share": {k: round(float(v), 4) for k, v in tr.exit.value_counts(normalize=True).items()},
        "long_short": {("long" if k == 1 else "short"): {"n": int(len(g)), "mean_net_R": round(float(g.net_R.mean()), 4)}
                       for k, g in tr.groupby("side")},
        "route_5m": {k: {"n": int(len(g)), "mean_net_R": round(float(g.net_R.mean()), 4)}
                     for k, g in tr.groupby("route_5m")},
        "net_R_by_year": {int(k): round(float(v), 4) for k, v in tr.groupby(yr).net_R.mean().items()},
        "placebo_mean_net_R": round(float(placebo.net_R.mean()), 4) if len(placebo) else None,
        "sensitivity_mean_net_R": {k: round(float(v.net_R.mean()), 4) for k, v in sens.items()},
    }
    if tr.route_1m.notna().any():
        out["route_1m"] = {k: int(v) for k, v in tr.route_1m.value_counts().items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        from h10_synth import random_walk_bars
        tmp = Path(tempfile.mkdtemp())
        shutil.copy(ROOT / "research_log" / "trials.jsonl", tmp / "trials.jsonl")
        ledger = TrialLedger(path=tmp / "trials.jsonl")
        data = {i: random_walk_bars(n_days=400, seed=k, start_price=4000.0 * (k + 1), cid=k + 1)
                for k, i in enumerate(INSTRUMENTS)}
        days = {i: pd.DatetimeIndex(sorted(d.trading_day.unique()))[10:] for i, d in data.items()}
        fp = "dry-run"
    else:
        ledger = TrialLedger()
        ok, bad = ledger.verify()
        if not ok:
            raise SystemExit(f"ledger chain broken at row {bad}")
        check = json.loads((ROOT / "research_log" / "data_check_h10.json").read_text())
        if not check.get("pass"):
            raise SystemExit("data acceptance check has not passed")
        excluded = set(pd.to_datetime(check["sessions"]["excluded_final"]))
        sessions = [d for d in full_sessions(*RES) if d not in excluded]
        data = {}
        for i in INSTRUMENTS:
            b = load_bars(i, root=ROOT)
            data[i] = b[b["trading_day"] <= pd.Timestamp(RES[1])]
        days = {i: sessions for i in INSTRUMENTS}
        fp = fingerprint()

    results, all_diag = {}, {}
    for v in ("H10.a", "H10.b"):
        p = registered(v)
        per = {}
        for inst in INSTRUMENTS:
            bars = data[inst]
            contract = contract_by_day(bars)
            tr, notes = run_days(bars, contract, days[inst], p, inst, v[-1])
            plc, _ = run_days(bars, contract, days[inst], p, inst, v[-1], placebo_seed=p["placebo_seed"])
            sens = {s: run_days(bars, contract, days[inst], p, inst, v[-1], sens=s)[0]
                    for s in ("emini", "slip2", "zero")}
            exp = Experiment("H10", v, p, phase="research", data_fingerprint=fp, ledger=ledger, log=False)
            if len(tr) >= 4:
                ev = events_from(tr)
                res = exp.score(np.ones((1, len(ev))), ev)
            else:
                res = {"verdict": "FAIL", "n_traded": int(len(tr)), "dsr": 0.0, "checks": [],
                       "note": "fewer than 4 trades; not scorable"}
            res["mode"] = "rule"
            res["skipped_splits"] = []
            per[inst] = (res, tr, notes, exp)
            all_diag[f"{v} {inst}"] = {"day_notes": notes, **diagnostics(tr, plc, sens)}
            tr.to_csv(ROOT / "research_log" / f"h10_trades_{v}_{inst}.csv", index=False)
            print(report(res, f"{v} on {inst}") if res.get("checks") else f"{v} on {inst}: {res}")
            print(json.dumps(all_diag[f"{v} {inst}"], indent=1, default=str))

        worse = min(INSTRUMENTS, key=lambda i: (per[i][0].get("dsr") if per[i][0].get("dsr") is not None
                                                 and np.isfinite(per[i][0].get("dsr")) else -1))
        res_w, _, _, exp_w = per[worse]
        other = [i for i in INSTRUMENTS if i != worse][0]
        both = all(per[i][0]["verdict"] == "PASS" for i in INSTRUMENTS)
        rec = dict(res_w)
        rec["verdict"] = "PASS" if both else "FAIL"
        rec["instrument_scored"] = worse
        rec["rule"] = "B2: one row per variant, worse-DSR instrument, PASS only if both instruments pass"
        o = per[other][0]
        rec["other_instrument"] = {k: (None if isinstance(o.get(k), float) and not np.isfinite(o.get(k)) else o.get(k))
                                   for k in ("verdict", "n_traded", "mean_net", "t_net", "dsr", "mean_zero_cost",
                                             "best_path_sr", "top_ticker_share")}
        rec["other_instrument"]["instrument"] = other
        exp_w.log = True
        exp_w._record(rec)
        results[v] = rec
        print(f"\n>>> {v}: ledger row written, scored on {worse}, verdict {rec['verdict']}\n")

    out = ROOT / "research_log" / ("h10_results_dryrun.json" if args.dry_run else "h10_results.json")
    out.write_text(json.dumps({"verdicts": {v: r["verdict"] for v, r in results.items()},
                               "diagnostics": all_diag}, indent=1, default=str), encoding="utf-8")
    if not args.dry_run:
        print("ledger verify:", ledger.verify(), "rows:", len(ledger.rows()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
