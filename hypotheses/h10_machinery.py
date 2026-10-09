"""
H10 machinery checks (PREREGISTRATION_ICT.md, "Before any real data").
No real data is read. Nothing is written to the trial ledger.

  1a  full pipeline on random-walk bars: reports trade count and mean R
  1b  trade simulator on many random entries on random-walk bars:
      zero-cost mean R near 0, net mean R near minus the average cost in R
  2   planted day: one textbook long, built bar by bar, whose sweep, 5m
      confirmation, continuation gap, equilibrium, 1m trigger, entry, stop,
      target and exit were worked out by hand (comments below). Checked for
      both variants, and as a short by reflecting the same day (p -> 200 - p).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from h10_run import registered, run_days                     # noqa: E402
from h10_synth import random_walk_bars                       # noqa: E402
from quantsys.intraday.build import DayBuilder               # noqa: E402
from quantsys.intraday.data import contract_by_day           # noqa: E402
from quantsys.intraday.ict import Setup, best_of_day, simulate  # noqa: E402

ET = "America/New_York"
FAILS: list[str] = []


def check(name, got, want, tol=1e-6):
    ok = (got == want) if isinstance(want, str) or want is None else abs(got - want) <= tol
    print(f"   [{'ok' if ok else 'FAIL'}] {name}: got {got}, want {want}")
    if not ok:
        FAILS.append(name)


# --------------------------------------------------------------------------- #
# 2. Planted day
# --------------------------------------------------------------------------- #


def flat(ts, px):
    return [(t, px, px, px, px) for t in ts]


def planted_bars() -> pd.DataFrame:
    """Seven trading days; the setup is on the last one (2030-01-15, a Tuesday).

    Previous days: flat at 104, except the previous day has a 12:00 spike bar
    (h 108, l 101): PDH 108, PDL 101, and 1H swings at 108 / 101.
    Day d overnight: flat 104; Asia 21:00 bar h 106 l 103 (AsiaH/L, 1H swing);
    London 03:00 bar h 105.75 l 103.5 (LondonH/L, 1H swing); from 05:00 flat 104.5.

    RTH, 5m bars (o h l c), built from the 1m bars below:
      b0 09:30 104.5 104.5  104.0  104.0
      b1 09:35 104.0 104.25 103.75 104.0
      b2 09:40 104.0 105.0  104.0  104.75   5m swing high 105.0
      b3 09:45 104.75 104.75 104.0 104.0
      b4 09:50 104.0 104.25 103.5  103.75
      b5 09:55 103.75 103.75 102.5 103.25   S1 sweep of AsiaL 103 (and LondonL 103.5), closes back
                                            above 103 -> X 102.5, T_s 10:00
      b6 10:00 103.25 104.5 103.25 104.25   S2: bearish 5m FVG (b3,b4,b5) top 104.0 is closed
                                            above -> 5m IFVG, T_c 10:05
      b7 10:05 104.25 105.5 104.25 105.25   S3: bullish FVG (b5,b6,b7) [103.75, 104.25], E 104.0,
                                            T_0 10:10
    1m after T_0:
      10:10 105.25 105.25 104.75 104.75
      10:11 104.75 104.75 104.25 104.25
      10:12 104.25 104.25 104.0  104.0    S4 tap of E -> T_e 10:13
      10:13 104.0  104.25 103.75 104.0    pullback low P 103.75; H10.b limit fill (trades 1 tick through E)
      10:14 104.0  104.5  104.0  104.5
      10:15 104.5  105.5  104.5  105.5    S5a: closes above bearish 1m FVG (10:10,10:11,10:12) top 104.75
      10:16 105.5  106.0  105.5  106.0    H10.a entry at open 105.5 + 1 tick = 105.75
      10:17 ... rises 0.25 a minute, then flat at 108.5

    H10.a: stop 103.75 - 0.25 = 103.5, R 2.25, needs >= 108.0: target PDH 108.0, hit when high
           reaches 108.25 at 10:25. gross R (108 - 105.5)/2.25 = 1.1111;
           net R ((108 - 105.75) x 2 - 1.50) / (2.25 x 2) = 0.6667 (MNQ, $2/pt, $1.50).
    H10.b: entry 104.0 at 10:13, stop 102.5 - 0.25 = 102.25, R 1.75, needs >= 105.75:
           target LondonH 105.75, hit when high reaches 106.0 at 10:16. gross 1.0;
           net ((105.75 - 104) x 2 - 1.5) / (1.75 x 2) = 0.5714.
    """
    days = pd.bdate_range("2030-01-07", "2030-01-15")
    rows = []
    for k, d in enumerate(days):
        start = (d - pd.Timedelta(days=1)).replace(hour=18)
        ts = pd.date_range(start, periods=23 * 60, freq="min")
        bars = {t: (104.0, 104.0, 104.0, 104.0) for t in ts}
        if k == len(days) - 2:
            bars[d.replace(hour=12)] = (104.0, 108.0, 101.0, 104.0)
        if k == len(days) - 1:
            bars[(d - pd.Timedelta(days=1)).replace(hour=21)] = (104.0, 106.0, 103.0, 104.0)
            bars[d.replace(hour=3)] = (104.0, 105.75, 103.5, 104.0)
            for t in ts:
                if t >= d.replace(hour=5):
                    bars[t] = (104.5, 104.5, 104.5, 104.5)
            bars[d.replace(hour=5)] = (104.0, 104.5, 104.0, 104.5)
            rth = [
                # b0 09:30
                (104.5, 104.5, 104.25, 104.25), (104.25, 104.25, 104.0, 104.0), (104.0, 104.25, 104.0, 104.0),
                (104.0, 104.0, 104.0, 104.0), (104.0, 104.0, 104.0, 104.0),
                # b1 09:35
                (104.0, 104.0, 103.75, 103.75), (103.75, 104.0, 103.75, 104.0), (104.0, 104.25, 104.0, 104.25),
                (104.25, 104.25, 104.0, 104.0), (104.0, 104.0, 104.0, 104.0),
                # b2 09:40
                (104.0, 104.25, 104.0, 104.25), (104.25, 104.5, 104.25, 104.5), (104.5, 105.0, 104.5, 105.0),
                (105.0, 105.0, 104.75, 104.75), (104.75, 104.75, 104.75, 104.75),
                # b3 09:45
                (104.75, 104.75, 104.5, 104.5), (104.5, 104.5, 104.25, 104.25), (104.25, 104.25, 104.0, 104.0),
                (104.0, 104.0, 104.0, 104.0), (104.0, 104.0, 104.0, 104.0),
                # b4 09:50
                (104.0, 104.25, 104.0, 104.25), (104.25, 104.25, 103.75, 103.75), (103.75, 103.75, 103.5, 103.5),
                (103.5, 103.75, 103.5, 103.75), (103.75, 103.75, 103.75, 103.75),
                # b5 09:55
                (103.75, 103.75, 103.25, 103.25), (103.25, 103.25, 102.75, 102.75), (102.75, 102.75, 102.5, 102.5),
                (102.5, 103.0, 102.5, 103.0), (103.0, 103.25, 103.0, 103.25),
                # b6 10:00
                (103.25, 103.5, 103.25, 103.5), (103.5, 103.75, 103.5, 103.75), (103.75, 104.0, 103.75, 104.0),
                (104.0, 104.5, 104.0, 104.25), (104.25, 104.25, 104.25, 104.25),
                # b7 10:05
                (104.25, 104.5, 104.25, 104.5), (104.5, 104.75, 104.5, 104.75), (104.75, 105.0, 104.75, 105.0),
                (105.0, 105.25, 105.0, 105.25), (105.25, 105.5, 105.25, 105.25),
                # 10:10 .. 10:16
                (105.25, 105.25, 104.75, 104.75), (104.75, 104.75, 104.25, 104.25), (104.25, 104.25, 104.0, 104.0),
                (104.0, 104.25, 103.75, 104.0), (104.0, 104.5, 104.0, 104.5), (104.5, 105.5, 104.5, 105.5),
                (105.5, 106.0, 105.5, 106.0),
            ]
            px = 106.0
            for _ in range(10):  # 10:17 .. 10:26, +0.25 a minute up to 108.5
                rth.append((px, px + 0.25, px, px + 0.25))
                px += 0.25
            t0 = d.replace(hour=9, minute=30)
            for i, b in enumerate(rth):
                bars[t0 + pd.Timedelta(minutes=i)] = b
            after = t0 + pd.Timedelta(minutes=len(rth))
            for t in ts:
                if t >= after:
                    bars[t] = (px, px, px, px)
        for t in ts:
            o, h, l, c = bars[t]
            rows.append((t, d, o, h, l, c))
    df = pd.DataFrame(rows, columns=["ts", "trading_day", "open", "high", "low", "close"])
    df["ts_et"] = df["ts"].dt.tz_localize(ET)
    df = df.drop(columns="ts")
    df["instrument_id"] = 7
    df["volume"] = 1
    df["in_v0"] = True
    return df


def reflect(df: pd.DataFrame, around: float = 200.0) -> pd.DataFrame:
    r = df.copy()
    r["open"], r["close"] = around - df["open"], around - df["close"]
    r["high"], r["low"] = around - df["low"], around - df["high"]
    return r


def planted_checks():
    print("\n2. Planted textbook day")
    for mirror in (False, True):
        df = planted_bars()
        if mirror:
            df = reflect(df)
        c = contract_by_day(df)
        d = pd.Timestamp("2030-01-15")
        tag = "short (reflected)" if mirror else "long"
        for v, exp in (("H10.a", dict(t=10 * 60 + 16, fill=105.75, raw=105.5, stop=103.5, tgt=108.0,
                                      exit="target", exit_t=10 * 60 + 25, gross=2.5 / 2.25, net=3.0 / 4.5,
                                      r5="ifvg", r1="ifvg")),
                       ("H10.b", dict(t=10 * 60 + 13, fill=104.0, raw=104.0, stop=102.25, tgt=105.75,
                                      exit="target", exit_t=10 * 60 + 16, gross=1.0, net=2.0 / 3.5,
                                      r5="ifvg", r1=None))):
            p = registered(v)
            day = DayBuilder(df, c, p).build(d)
            s, od, note = best_of_day(day, p, v[-1])
            print(f"   {v} {tag}: {note}")
            if s is None:
                FAILS.append(f"{v} {tag}: no setup found")
                print("   [FAIL] no setup found")
                continue
            sgn = -1 if mirror else 1
            # oriented prices: the long chart as is; for the reflected day the
            # mirror of (200 - p) is p - 200, so +200 maps back to the long chart
            back = (lambda x: x + 200.0) if mirror else (lambda x: x)
            check(f"{v} {tag} side", s.side, sgn)
            check(f"{v} {tag} entry time", s.entry_t - day.d0, exp["t"])
            check(f"{v} {tag} entry fill", back(s.entry_fill), exp["fill"])
            check(f"{v} {tag} stop", back(s.stop), exp["stop"])
            check(f"{v} {tag} target", back(s.target), exp["tgt"])
            check(f"{v} {tag} 5m route", s.meta["route_5m"], exp["r5"])
            if exp["r1"]:
                check(f"{v} {tag} 1m route", s.meta["route_1m"], exp["r1"])
            check(f"{v} {tag} swept level", s.meta["level"], "AsiaH" if mirror else "AsiaL")
            r = simulate(od, s, p, 2.0, 1.5)
            check(f"{v} {tag} exit", r["exit"], exp["exit"])
            check(f"{v} {tag} exit time", r["exit_t"] - day.d0, exp["exit_t"])
            check(f"{v} {tag} gross R", r["gross_R"], exp["gross"])
            check(f"{v} {tag} net R", r["net_R"], exp["net"])


# --------------------------------------------------------------------------- #
# 1. Random walk
# --------------------------------------------------------------------------- #


def random_walk_checks():
    print("1a. Full pipeline on random-walk bars (1,500 days)")
    b = random_walk_bars(n_days=1500, seed=2)
    c = contract_by_day(b)
    days = pd.DatetimeIndex(sorted(b.trading_day.unique()))[10:]
    for v in ("H10.a", "H10.b"):
        tr, notes = run_days(b, c, days, registered(v), "NQ", v[-1])
        print(f"   {v}: {len(tr)} trades in {len(days)} days; "
              f"mean gross R {tr.gross_R.mean():+.3f}, net R {tr.net_R.mean():+.3f}")

    print("\n1b. Trade simulator on 20,000 random entries (random walk, MNQ costs)")
    p = registered("H10.a")
    builder = DayBuilder(b, c, p)
    rng = np.random.default_rng(11)
    rows = []
    for d in rng.choice(days, size=400, replace=False):
        day = builder.build(pd.Timestamp(d))
        for _ in range(50):
            side = int(rng.choice([-1, 1]))
            od = day if side == 1 else day.mirror()
            et = day.d0 + int(rng.integers(9 * 60 + 35, 11 * 60 + 30))
            i = int(np.searchsorted(od.m1.t, et))
            raw = float(od.m1.o[i])
            fill = raw + 0.25
            risk = 0.25 * int(rng.integers(8, 41))
            s = Setup(side, "a", int(od.m1.t[i]), fill, raw, fill - risk, fill + risk * float(rng.uniform(1, 3)), {})
            r = simulate(od, s, p, 2.0, 1.5)
            r2 = simulate(od, Setup(side, "a", s.entry_t, raw, raw, raw - risk, raw + (s.target - fill), {}),
                          p, 2.0, 0.0, slip_ticks=0)
            rows.append((r["gross_R"], r["net_R"], r["cost_R"], r2["net_R"]))
    a = np.array(rows)
    n = len(a)
    print(f"   n {n}; truly cost-free mean R {a[:, 3].mean():+.4f} (se {a[:, 3].std() / np.sqrt(n):.4f})")
    print(f"   with costs: gross {a[:, 0].mean():+.4f}, net {a[:, 1].mean():+.4f}, "
          f"avg cost {a[:, 2].mean():.4f}; net - (cost-free - cost) = "
          f"{a[:, 1].mean() - (a[:, 3].mean() - a[:, 2].mean()):+.4f}")
    if abs(a[:, 3].mean()) > 4 * a[:, 3].std() / np.sqrt(n) + 0.02:
        FAILS.append("1b cost-free mean R not near 0")


if __name__ == "__main__":
    random_walk_checks()
    planted_checks()
    print("\nMACHINERY:", "PASS" if not FAILS else f"FAIL {FAILS}")
    sys.exit(1 if FAILS else 0)
