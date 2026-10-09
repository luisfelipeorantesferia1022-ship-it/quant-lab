"""
Build one `Day` (ict.Day) per instrument and trading day from the union bars
(data.load_bars): the day's contract, its 1m and 5m bars, and its D1 levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantsys.intraday.ict import Bars, Day, Level, aggregate, set_breaches, swing_highs

TICK = 0.25


def to_minutes(ts_et: pd.Series) -> np.ndarray:
    """ET wall-clock minutes since 1970-01-01 (naive), int64."""
    naive = ts_et.dt.tz_localize(None)
    ns = naive.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return ns // 60_000_000_000


class DayBuilder:
    def __init__(self, bars: pd.DataFrame, contract: pd.Series, p: dict):
        """bars: union bars from data.load_bars; contract: data.contract_by_day."""
        self.p = p
        self.contract = contract
        b = bars.sort_values(["instrument_id", "ts_et"])
        self.days = pd.DatetimeIndex(sorted(bars["trading_day"].unique()))
        self.day_pos = {d: i for i, d in enumerate(self.days)}
        self.by_c: dict[int, dict] = {}
        for cid, g in b.groupby("instrument_id", sort=False):
            self.by_c[int(cid)] = {
                "t": to_minutes(g["ts_et"]),
                "td": g["trading_day"].to_numpy(),
                "o": g["open"].to_numpy(float), "h": g["high"].to_numpy(float),
                "l": g["low"].to_numpy(float), "c": g["close"].to_numpy(float),
            }

    def _slice(self, cid: int, d_from: pd.Timestamp, d_to: pd.Timestamp) -> Bars:
        a = self.by_c[cid]
        m = (a["td"] >= np.datetime64(d_from)) & (a["td"] <= np.datetime64(d_to))
        return Bars(a["t"][m], a["o"][m], a["h"][m], a["l"][m], a["c"][m], 1)

    def build(self, d: pd.Timestamp) -> Day | None:
        if d not in self.contract.index or d not in self.day_pos:
            return None
        cid = int(self.contract.loc[d])
        if cid not in self.by_c:
            return None
        i = self.day_pos[d]
        if i < 6:
            return None
        prev = self.days[i - 1]
        m1 = self._slice(cid, d, d)
        if len(m1) < 100:
            return None
        d0 = int((np.datetime64(d, "m") - np.datetime64("1970-01-01T00:00", "m")).astype(np.int64))
        lv = self.p["levels"]
        levels: list[Level] = []

        # PDH / PDL: previous trading day, full session, same contract
        pb = self._slice(cid, prev, prev)
        if len(pb):
            est = int(pb.t[-1] + 1)
            levels += [Level(float(pb.h.max()), "H", "PDH", est), Level(float(pb.l.min()), "L", "PDL", est)]
        # Asia 20:00-23:59 on the evening opening day d; London 02:00-04:59 on day d
        for name, a, z in (("Asia", -240, 0), ("London", 120, 300)):
            m = (m1.t >= d0 + a) & (m1.t < d0 + z)
            if m.any():
                levels += [Level(float(m1.h[m].max()), "H", f"{name}H", d0 + z),
                           Level(float(m1.l[m].min()), "L", f"{name}L", d0 + z)]
        # 1H swings: previous 5 trading days through 09:00 on day d
        hs = lv["h1_swings"]
        first = self.days[i - hs["lookback_trading_days"]]
        hist = self._slice(cid, first, d)
        cut = hist.t < d0 + 9 * 60
        h1 = aggregate(Bars(hist.t[cut], hist.o[cut], hist.h[cut], hist.l[cut], hist.c[cut], 1), 60)
        k = hs["bars_each_side"]
        sw_h = swing_highs(h1, k)
        sw_l = swing_highs(h1.mirror(), k)
        swing_levels = []
        for j in np.flatnonzero(sw_h):
            if j + k < len(h1):
                swing_levels.append(Level(float(h1.h[j]), "H", "H1swingH", int(h1.end[j + k])))
        for j in np.flatnonzero(sw_l):
            if j + k < len(h1):
                swing_levels.append(Level(float(h1.l[j]), "L", "H1swingL", int(h1.end[j + k])))
        # intact through the start of day d: check breaches over the history
        set_breaches(swing_levels, hist, TICK)
        day_start = int(m1.t[0])
        levels += [s for s in swing_levels if s.breach >= day_start]

        set_breaches([x for x in levels if x.name not in ("H1swingH", "H1swingL")], m1, TICK)
        m5 = aggregate(m1, 5)
        return Day(m1, m5, levels, d0, TICK, {"day": str(d.date()), "contract": cid})
