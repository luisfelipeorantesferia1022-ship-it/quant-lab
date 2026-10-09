"""Run H10 over a set of days: detection, simulation, trade table."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantsys.intraday.build import DayBuilder
from quantsys.intraday.ict import best_of_day, simulate, Setup

def registered(variant):
    reg = json.loads((ROOT / "config" / "preregistration.json").read_text())
    return reg["hypotheses"]["H10"]["variants"][variant]["params"]

def run_days(bars, contract, days, p, inst, variant_letter, sens=None, placebo_seed=None):
    """One trade at most per day. sens: None | 'emini' | 'slip2' | 'zero'."""
    builder = DayBuilder(bars, contract, p)
    pv = p["costs"]["point_value"][inst]
    comm = p["costs"]["commission_rt_usd"]
    slip = None
    if sens == "emini":
        pv, comm = {"NQ": 20.0, "ES": 50.0}[inst], 6.0
    elif sens == "slip2":
        slip = 2
    pp = p
    if slip is not None:
        pp = json.loads(json.dumps(p)); pp["costs"]["slippage_ticks_market_fill"] = slip
    rng = np.random.default_rng(placebo_seed) if placebo_seed is not None else None
    out, notes = [], {"none": 0, "tie": 0, "long": 0, "short": 0, "nobuild": 0}
    for d in days:
        day = builder.build(d)
        if day is None:
            notes["nobuild"] += 1; continue
        s, od, note = best_of_day(day, pp, variant_letter)
        notes[note] += 1
        if s is None:
            continue
        side = s.side
        if rng is not None:
            side = int(rng.choice([-1, 1]))
            if side != s.side:
                od = day.mirror() if s.side == 1 else day
                raw = -s.entry_raw
                fill = raw + (pp["costs"]["slippage_ticks_market_fill"] * day.tick if variant_letter == "a" else 0.0)
                risk = s.entry_fill - s.stop
                tdist = s.target - s.entry_fill
                s = Setup(side, s.variant, s.entry_t, fill, raw, fill - risk, fill + tdist, s.meta)
        r = simulate(od, s, pp, pv, comm, slip_ticks=slip)
        if sens == "zero":
            r["net_R"] = r["gross_R"]; r["cost_R"] = 0.0
        d0 = day.d0
        out.append({"day": d, "inst": inst, "side": side, "entry_min": s.entry_t - d0,
                    "exit_min": r["exit_t"] - d0, "risk_pts": r["risk_pts"], "exit": r["exit"],
                    "gross_R": r["gross_R"], "net_R": r["net_R"], "cost_R": r["cost_R"],
                    "route_5m": s.meta.get("route_5m"), "route_1m": s.meta.get("route_1m"),
                    "level": s.meta.get("level")})
    return pd.DataFrame(out), notes
