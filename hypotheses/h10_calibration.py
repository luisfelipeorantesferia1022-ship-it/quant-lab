"""
H10 calibration sample (2010-06-07 to 2010-12-31): detect setups and draw them,
each chart ENDING AT THE ENTRY BAR. No exit, P&L, R or win rate is computed or
shown, as registered. Output: research_log/h10_calibration/ (charts + setups.csv).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from h10_run import registered
from quantsys.intraday.build import DayBuilder
from quantsys.intraday.data import contract_by_day, full_sessions, load_bars
from quantsys.intraday.ict import best_of_day

CAL = ("2010-06-07", "2010-12-31")
OUT = ROOT / "research_log" / "h10_calibration"


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def draw(day, s, inst, v, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sg = s.side
    f = (lambda x: x) if sg == 1 else (lambda x: -x)      # oriented -> real chart prices
    m5, m1, d0 = day.m5, day.m1, day.d0
    t_lo, t_hi = d0 + 8 * 60, s.entry_t + 1               # 08:00 .. entry bar
    fig, (a5, a1) = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [3, 2]})
    for ax, b, w in ((a5, m5, 5), (a1, m1, 1)):
        sel = (b.t >= (t_lo if ax is a5 else s.meta["T0"] - 40)) & (b.t < t_hi)
        for t, o, h, l, c in zip(b.t[sel], b.o[sel], b.h[sel], b.l[sel], b.c[sel]):
            o, h, l, c = f(o), f(h), f(l), f(c)
            x = (t - d0) / 60
            col = "#2a7" if c >= o else "#c44"
            ax.plot([x + w / 120, x + w / 120], [min(l, h), max(l, h)], color=col, lw=0.8)
            ax.add_patch(Rectangle((x + w / 600, min(o, c)), w / 75, max(abs(c - o), 0.05),
                                   color=col, ec=col))
    mm = s.meta
    for lv in day.levels:
        if lv.breach < d0 + 9 * 60 + 30 and lv.name != mm["level"]:
            continue
        kind = ("H" if lv.kind == "H" else "L") if sg == 1 else ("L" if lv.kind == "H" else "H")
        a5.axhline(f(lv.price), ls=":", lw=0.7, color="#888")
        a5.text(8.0, f(lv.price), f" {lv.name} {f(lv.price):.2f}", fontsize=7, color="#666", va="bottom")
    X = lambda m: (m - d0) / 60
    a5.axvline(X(mm["sweep_t"]), color="#a0a", lw=0.8); a5.text(X(mm["sweep_t"]), a5.get_ylim()[1], " sweep", color="#a0a", fontsize=8, va="top")
    a5.axhline(f(mm["level_price"]), color="#a0a", lw=1.2)
    a5.axhline(f(mm["X"]), color="#a0a", lw=0.8, ls="--"); a5.text(8.0, f(mm["X"]), " X (sweep extreme)", color="#a0a", fontsize=7)
    a5.axvline(X(mm["Tc"]), color="#05c", lw=0.8); a5.text(X(mm["Tc"]), a5.get_ylim()[0], f" 5m {mm['route_5m']} @ {f(mm['ref_5m']):.2f}", color="#05c", fontsize=8)
    a5.axhline(f(mm["ref_5m"]), color="#05c", lw=0.8, ls="--")
    lo, hi = sorted([f(mm["fvg_bottom"]), f(mm["fvg_top"])])
    for ax in (a5, a1):
        ax.axhspan(lo, hi, color="#fc0", alpha=0.25)
        ax.axhline(f(mm["E"]), color="#c80", lw=1)
        ax.axvline(X(mm["T0"]), color="#c80", lw=0.8)
        ax.axvline(X(s.entry_t), color="k", lw=1)
        ax.axhline(f(s.entry_fill), color="k", lw=1)
        ax.axhline(f(s.stop), color="#c00", lw=1.2)
        ax.axhline(f(s.target), color="#080", lw=1.2)
    if "ref_1m" in mm:
        a1.axhline(f(mm["ref_1m"]), color="#05c", lw=0.8, ls="--")
        a1.axvline(X(mm["trigger_t"]), color="#05c", lw=0.8)
    title = (f"{inst} {day.info['day']}  {v}  {'LONG' if sg == 1 else 'SHORT'}   swept {mm['level']} {f(mm['level_price']):.2f}"
             f" at {hhmm(mm['sweep_t'] - d0)}, X {f(mm['X']):.2f};  5m {mm['route_5m']} at {hhmm(mm['Tc'] - d0)};"
             f"  gap [{lo:.2f},{hi:.2f}] E {f(mm['E']):.2f}\n"
             f"entry {hhmm(s.entry_t - d0)} @ {f(s.entry_fill):.2f}  stop {f(s.stop):.2f}  target {f(s.target):.2f}"
             + (f"   1m {mm['route_1m']} @ {f(mm['ref_1m']):.2f} at {hhmm(mm['trigger_t'] - d0)}" if 'route_1m' in mm else "")
             + "   (chart ends at entry)")
    a5.set_title(title, fontsize=8.5, loc="left")
    a1.set_xlabel("hour (ET)")
    for ax in (a5, a1):
        ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    excluded = set(pd.to_datetime(json.loads((ROOT / "research_log" / "data_check_h10.json").read_text())
                                  ["sessions"]["excluded_final"]))
    sessions = [d for d in full_sessions(*CAL) if d not in excluded]
    rows = []
    for inst in ("ES", "NQ"):
        bars = load_bars(inst, root=ROOT)
        bars = bars[bars["trading_day"] <= pd.Timestamp("2011-01-01")]
        contract = contract_by_day(bars)
        for v in ("H10.a", "H10.b"):
            p = registered(v)
            B = DayBuilder(bars, contract, p)
            for d in sessions:
                day = B.build(d)
                if day is None:
                    continue
                s, od, note = best_of_day(day, p, v[-1])
                if s is None:
                    rows.append({"inst": inst, "variant": v, "day": d.date(), "note": note}); continue
                png = OUT / f"{inst}_{d.date()}_{v}.png"
                draw(od, s, inst, v, png)
                m = s.meta
                sg = s.side; f = (lambda x: x) if sg == 1 else (lambda x: -x)
                rows.append({"inst": inst, "variant": v, "day": d.date(), "note": note, "side": sg,
                             "level": m["level"], "level_px": f(m["level_price"]), "sweep": hhmm(m["sweep_t"] - day.d0),
                             "X": f(m["X"]), "route_5m": m["route_5m"], "ref_5m": f(m["ref_5m"]), "Tc": hhmm(m["Tc"] - day.d0),
                             "fvg_lo": min(f(m["fvg_bottom"]), f(m["fvg_top"])), "fvg_hi": max(f(m["fvg_bottom"]), f(m["fvg_top"])),
                             "E": f(m["E"]), "T0": hhmm(m["T0"] - day.d0), "route_1m": m.get("route_1m"),
                             "ref_1m": f(m["ref_1m"]) if "ref_1m" in m else None,
                             "entry": hhmm(s.entry_t - day.d0), "entry_fill": f(s.entry_fill),
                             "stop": f(s.stop), "target": f(s.target), "chart": png.name})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "setups.csv", index=False)
    print(df.groupby(["inst", "variant", "note"]).size().unstack(fill_value=0))
    print("days:", len(sessions))


if __name__ == "__main__":
    main()
