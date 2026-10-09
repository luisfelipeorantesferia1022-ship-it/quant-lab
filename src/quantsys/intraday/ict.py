"""
H10 detector and trade simulator: the TJR setup, exactly as written in
PREREGISTRATION_ICT.md. Section names (D1, S1, ...) refer to that file.

ONE DIRECTION, MIRRORED
    Only the long setup is coded. A short is found by running the same code on
    the mirrored day: every price p becomes -p, highs and lows swap, high-type
    levels become low-type. Ticks, gaps, swings and slippage are symmetric, so
    a long in the mirror is exactly the registered short in the original.

TIME
    All times are integer minutes on the ET wall clock (DST-aware, naive), so
    10:30 ET is 10:30 whatever the season. A bar stamped t covers [t, t+N).
    A bar is usable only once it has ended.

CHOICES THE TEXT LEAVES OPEN (implementation notes, fixed before any run)
    * Several low-type levels swept by the same 5m bar: the lowest one is L
      (any level the close-back clears is cleared at the lowest one too).
    * "Most recent" swing or gap: the latest one by bar index.
    * A long and a short entry in the same minute: no trade that day.
    * An entry bar (or H10.b fill bar) that also trades below X: entered,
      then stopped (stop-first).
    * H10.b limit price when the gap midpoint E falls between ticks: the next
      tick toward the market (amendment I-A3). The S4 tap test in H10.a is
      unaffected ("trades at or below E" is the same either way).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INF = np.iinfo(np.int64).max // 4


def hm(h: int, m: int = 0) -> int:
    return h * 60 + m


# --------------------------------------------------------------------------- #
# Bars
# --------------------------------------------------------------------------- #


@dataclass
class Bars:
    t: np.ndarray      # start, minutes (int64)
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    n: int             # bar length in minutes

    @property
    def end(self) -> np.ndarray:
        return self.t + self.n

    def __len__(self) -> int:
        return len(self.t)

    def mirror(self) -> "Bars":
        return Bars(self.t, -self.o, -self.l, -self.h, -self.c, self.n)

    def atr14(self) -> np.ndarray:
        """ATR at bar i = mean true range of the 14 bars ending just before i."""
        pc = np.r_[np.nan, self.c[:-1]]
        tr = np.maximum(self.h, np.where(np.isnan(pc), self.h, pc)) - \
            np.minimum(self.l, np.where(np.isnan(pc), self.l, pc))
        cs = np.r_[0.0, np.cumsum(tr)]
        out = np.full(len(tr), np.nan)
        i = np.arange(14, len(tr))
        out[i] = (cs[i] - cs[i - 14]) / 14.0
        return out


def aggregate(b1: Bars, n: int) -> Bars:
    """1-minute bars -> n-minute bars over [k*n, (k+1)*n)."""
    key = (b1.t // n) * n
    starts, idx = np.unique(key, return_index=True)
    ends = np.r_[idx[1:], len(key)]
    o = b1.o[idx]
    c = b1.c[ends - 1]
    h = np.maximum.reduceat(b1.h, idx)
    l = np.minimum.reduceat(b1.l, idx)
    return Bars(starts.astype(np.int64), o, h, l, c, n)


def swing_highs(b: Bars, k: int) -> np.ndarray:
    """Boolean: high strictly above the k bars before and the k bars after."""
    n = len(b)
    out = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return out
    h = b.h
    ok = np.ones(n - 2 * k, dtype=bool)
    mid = h[k:n - k]
    for s in range(1, k + 1):
        ok &= mid > h[k - s:n - k - s]
        ok &= mid > h[k + s:n - k + s]
    out[k:n - k] = ok
    return out


# --------------------------------------------------------------------------- #
# Levels (D1)
# --------------------------------------------------------------------------- #


@dataclass
class Level:
    price: float
    kind: str          # "H" (high-type) or "L" (low-type)
    name: str
    est: int           # minute the level becomes known
    breach: int = INF  # start minute of the first 1m bar trading >= 1 tick beyond it

    def mirrored(self) -> "Level":
        return Level(-self.price, "L" if self.kind == "H" else "H", self.name, self.est, self.breach)


def set_breaches(levels: list[Level], m1: Bars, tick: float) -> None:
    for lv in levels:
        after = m1.t >= lv.est
        if lv.kind == "H":
            hit = after & (m1.h >= lv.price + tick - 1e-9)
        else:
            hit = after & (m1.l <= lv.price - tick + 1e-9)
        w = np.flatnonzero(hit)
        lv.breach = int(m1.t[w[0]]) if len(w) else INF


# --------------------------------------------------------------------------- #
# Day context
# --------------------------------------------------------------------------- #


@dataclass
class Day:
    """Everything the detector needs for one instrument-day, long orientation."""
    m1: Bars                 # 1m bars of trading day d (18:00 prev evening .. close)
    m5: Bars                 # 5m bars built from m1
    levels: list[Level]
    d0: int                  # minute of 00:00 ET on day d (wall clock)
    tick: float
    info: dict = field(default_factory=dict)

    def mirror(self) -> "Day":
        return Day(self.m1.mirror(), self.m5.mirror(), [lv.mirrored() for lv in self.levels],
                   self.d0, self.tick, dict(self.info))


@dataclass
class Setup:
    side: int
    variant: str
    entry_t: int
    entry_fill: float
    entry_raw: float
    stop: float
    target: float
    meta: dict


# --------------------------------------------------------------------------- #
# Detection, long orientation
# --------------------------------------------------------------------------- #


def find_entry(day: Day, p: dict, variant: str, funnel: dict | None = None) -> Setup | None:
    """Earliest entry of the long setup on this day for one variant, or None.
    `funnel`, if given, counts how many candidate setups survive each step."""
    def _count(k):
        if funnel is not None:
            funnel[k] = funnel.get(k, 0) + 1
    m1, m5, tick, d0 = day.m1, day.m5, day.tick, day.d0
    if len(m5) < 20 or len(m1) < 50:
        return None
    sw = p["sweep"]
    win0 = d0 + _t(sw["window_start"])
    last_sweep_start = d0 + _t(sw["last_bar_start"])
    deadline = d0 + _t(p["entry_deadline"])
    flat = d0 + _t(p["flat_at"])
    breach_t = sw["breach_ticks"] * tick
    k_sw = p["swing_bars_each_side"]
    fmin = p["fvg_min_gap"]
    atr5 = m5.atr14()
    atr1 = m1.atr14()
    sh5 = swing_highs(m5, k_sw)
    sh1 = swing_highs(m1, k_sw)
    lows = [lv for lv in day.levels if lv.kind == "L"]
    highs = [lv for lv in day.levels if lv.kind == "H"]

    def gap_ok(size, atr):
        floor = fmin["ticks"] * tick
        need = max(floor, fmin["atr_mult"] * atr) if np.isfinite(atr) else np.inf
        return size >= need - 1e-9

    best: Setup | None = None
    sweep_bars = np.flatnonzero((m5.t >= win0) & (m5.t <= last_sweep_start))
    for b in sweep_bars:
        if best is not None and m5.t[b] >= best.entry_t:
            break
        bs = int(m5.t[b])
        # S1: intact low-type levels whose first breach lands inside this 5m bar
        swept = [lv for lv in lows if bs <= lv.breach < bs + 5 and lv.est <= bs
                 and m5.l[b] <= lv.price - breach_t + 1e-9]
        if not swept:
            continue
        _count('1_sweep_bar')
        L = min(swept, key=lambda lv: lv.price)
        cb = None
        for j in range(b, min(b + 3, len(m5))):
            if m5.t[j] > bs + 10:
                break
            if m5.c[j] > L.price + 1e-9:
                cb = j
                break
        if cb is None:
            continue
        _count('2_close_back')
        seg = slice(b, cb + 1)
        X = float(m5.l[seg].min())
        bx = b + int(np.argmin(m5.l[seg]))
        Ts = int(m5.end[cb])
        # first 1m bar after T_s trading below X voids the setup from then on
        below = np.flatnonzero((m1.t >= Ts) & (m1.l < X - 1e-9))
        void_x = int(m1.t[below[0]]) if len(below) else INF

        # S2: 5m confirmation
        Tc, route, ref5 = _confirm_5m(m5, sh5, atr5, gap_ok, bx, Ts, p)
        if Tc is None:
            continue
        _count('3_confirm_5m')
        # S3: continuation FVG
        fvg = _continuation_fvg(m5, atr5, gap_ok, bx, Tc, p)
        if fvg is None:
            continue
        _count('4_cont_fvg')
        bottom, top, T0 = fvg
        E = (bottom + top) / 2.0
        closes_below = np.flatnonzero((m5.end > T0) & (m5.c < bottom - 1e-9))
        void_fvg = int(m5.end[closes_below[0]]) if len(closes_below) else INF
        eq_win = p["equilibrium"]["max_minutes"]

        if variant == "a":
            # S4: equilibrium tap
            tap = np.flatnonzero((m1.t >= T0) & (m1.t < T0 + eq_win) & (m1.l <= E + 1e-9))
            if not len(tap):
                continue
            ti = int(tap[0])
            if m1.t[ti] >= void_fvg:
                continue
            _count('5_eq_tap')
            Te = int(m1.end[ti])
            trig = _trigger_1m(m1, sh1, atr1, gap_ok, T0, Te, void_fvg, p)
            if trig is None:
                continue
            _count('6_trigger_1m')
            g, P, route1, ref1 = trig
            if g + 1 >= len(m1):
                continue
            et = int(m1.t[g + 1])
            if et >= deadline or et > void_x or et >= flat:
                continue
            _count('7_entry_ok')
            slip = p["costs"]["slippage_ticks_market_fill"] * tick
            raw = float(m1.o[g + 1])
            fill = raw + slip
            st = p["stop"]
            stop = P - st["offset_ticks"] * tick
            if fill - stop < st["min_ticks"] * tick - 1e-9:
                stop = fill - st["min_ticks"] * tick
            meta_extra = {"Te": Te, "trigger_t": int(m1.t[g]), "route_1m": route1, "ref_1m": ref1, "P": P}
        else:
            lim = p["limit"]
            end_w = min(T0 + lim["max_minutes"], deadline)
            # amendment I-A3: a midpoint between two ticks cannot be a limit price;
            # the limit goes on the next tick toward the market (up for a long)
            Elim = float(np.ceil(E / tick - 1e-9) * tick)
            f = np.flatnonzero((m1.t >= T0) & (m1.t < end_w) & (m1.l <= Elim - tick + 1e-9))
            if not len(f):
                continue
            fi = int(f[0])
            et = int(m1.t[fi])
            if et >= void_fvg or et > void_x:
                continue
            _count('5_limit_fill')
            raw = fill = Elim
            stop = X - p["stop"]["offset_ticks"] * tick
            meta_extra = {}

        R = fill - stop
        if R <= 0:
            continue
        need = fill + p["target"]["min_r"] * R
        cands = [lv.price for lv in highs if lv.breach >= et and lv.est <= et
                 and lv.price >= need - 1e-9]
        if not cands:
            continue
        _count('8_target_found')
        target = min(cands)
        s = Setup(+1, variant, et, fill, raw, stop, target,
                  dict(sweep_t=bs, level=L.name, level_price=L.price, X=X, Ts=Ts, Tc=Tc,
                       route_5m=route, ref_5m=ref5, fvg_bottom=bottom, fvg_top=top, T0=T0, E=E, **meta_extra))
        if best is None or s.entry_t < best.entry_t:
            best = s
    return best


def _t(s: str) -> int:
    h, m = s.split(":")
    return hm(int(h), int(m))


def _confirm_5m(m5, sh5, atr5, gap_ok, bx, Ts, p):
    c = p["confirm_5m"]
    hi = Ts + c["max_minutes_after_sweep"]
    lb = int(m5.t[bx]) - c["structure_lookback_minutes"]
    ks = np.flatnonzero((m5.end >= Ts) & (m5.end <= hi))
    # BOS reference candidates: swing highs before bx, within the lookback
    cand_sw = [j for j in np.flatnonzero(sh5[:bx]) if m5.t[j] >= lb]
    # bearish FVGs whose third bar ended by the end of bx, unbroken until T_s
    gaps = []
    for i in range(max(0, bx - 60), bx + 1):
        if i + 2 >= len(m5) or m5.end[i + 2] > m5.end[bx] or m5.t[i] < lb:
            continue
        top = m5.l[i]
        size = top - m5.h[i + 2]
        if size <= 0 or not gap_ok(size, atr5[i]):
            continue
        later = np.arange(i + 3, len(m5))
        later = later[m5.end[later] <= Ts]
        if np.any(m5.c[later] > top + 1e-9):
            continue
        gaps.append(top)
    for k in ks:
        ref = [j for j in cand_sw if m5.end[min(j + 2, len(m5) - 1)] <= m5.end[k] and j + 2 < len(m5)]
        bos = bool(ref) and m5.c[k] > m5.h[max(ref)] + 1e-9
        ifvg = m5.end[k] > Ts and any(m5.c[k] > g + 1e-9 for g in gaps)
        if bos or ifvg:
            ref_px = float(m5.h[max(ref)]) if bos else float(min(g for g in gaps if m5.c[k] > g + 1e-9))
            return int(m5.end[k]), ("bos" if bos else "ifvg"), ref_px
    return None, None, None


def _continuation_fvg(m5, atr5, gap_ok, bx, Tc, p):
    lim = Tc + p["continuation_fvg_5m"]["max_minutes_after_confirm"]
    for i in range(max(0, bx - 1), len(m5) - 2):
        if m5.t[i + 1] < m5.t[bx]:
            continue
        if m5.end[i + 2] > lim:
            break
        bottom, top = m5.h[i], m5.l[i + 2]
        size = top - bottom
        if size <= 0 or not gap_ok(size, atr5[i]):
            continue
        T0 = max(int(m5.end[i + 2]), Tc)
        later = np.arange(i + 3, len(m5))
        later = later[m5.end[later] <= T0]
        if np.any(m5.c[later] < bottom - 1e-9):
            continue
        return float(bottom), float(top), T0
    return None


def _trigger_1m(m1, sh1, atr1, gap_ok, T0, Te, void_fvg, p):
    tr = p["trigger_1m"]
    lb = T0 - tr["structure_lookback_before_T0_minutes"]
    gs = np.flatnonzero((m1.t >= Te) & (m1.end <= Te + tr["max_minutes_after_eq"]) & (m1.end <= void_fvg))
    if not len(gs):
        return None
    first = int(np.searchsorted(m1.t, T0))
    lo_idx = int(np.searchsorted(m1.t, lb))
    for g in gs:
        seg = m1.l[first:g + 1]
        if not len(seg):
            continue
        pb = first + int(np.argmin(seg))
        P = float(m1.l[pb])
        # 1m BOS: most recent confirmed swing high in [lb, pb)
        js = [j for j in range(lo_idx, pb) if sh1[j] and j + 2 < len(m1) and m1.end[j + 2] <= m1.end[g]]
        if js and m1.c[g] > m1.h[max(js)] + 1e-9:
            return int(g), P, "bos", float(m1.h[max(js)])
        # 1m inverse FVG: bearish gap fully inside [lb, g), unbroken until g
        for i in range(lo_idx, g - 2):
            top = m1.l[i]
            size = top - m1.h[i + 2]
            if size <= 0 or not gap_ok(size, atr1[i]):
                continue
            if i + 3 <= g - 1 and np.any(m1.c[i + 3:g] > top + 1e-9):
                continue
            if m1.c[g] > top + 1e-9:
                return int(g), P, "ifvg", float(top)
    return None


# --------------------------------------------------------------------------- #
# Trade simulation, long orientation
# --------------------------------------------------------------------------- #


def simulate(day: Day, s: Setup, p: dict, pv: float, commission: float,
             slip_ticks: int | None = None) -> dict:
    m1, tick = day.m1, day.tick
    slip = (p["costs"]["slippage_ticks_market_fill"] if slip_ticks is None else slip_ticks) * tick
    flat = day.d0 + _t(p["flat_at"])
    e = int(np.searchsorted(m1.t, s.entry_t))
    exit_kind, exit_raw, exit_fill, exit_t = None, None, None, None
    for i in range(e, len(m1)):
        if m1.t[i] >= flat:
            exit_kind, exit_raw, exit_fill, exit_t = "time", float(m1.o[i]), float(m1.o[i]) - slip, int(m1.t[i])
            break
        hit_stop = m1.l[i] <= s.stop + 1e-9
        hit_tgt = m1.h[i] >= s.target + tick - 1e-9
        if hit_stop:
            exit_kind, exit_raw, exit_fill, exit_t = "stop", s.stop, s.stop - slip, int(m1.t[i])
            break
        if hit_tgt:
            exit_kind, exit_raw, exit_fill, exit_t = "target", s.target, s.target, int(m1.t[i])
            break
    if exit_kind is None:  # no bar at or after 15:55 (data gap): last bar's close
        i = len(m1) - 1
        exit_kind, exit_raw, exit_fill, exit_t = "time", float(m1.c[i]), float(m1.c[i]) - slip, int(m1.t[i])
    risk = s.entry_fill - s.stop
    net_R = ((exit_fill - s.entry_fill) * pv - commission) / (risk * pv)
    gross_R = (exit_raw - s.entry_raw) / risk
    return {"exit": exit_kind, "exit_t": exit_t, "exit_fill": exit_fill, "exit_raw": exit_raw,
            "risk_pts": risk, "gross_R": gross_R, "net_R": net_R, "cost_R": gross_R - net_R}


def best_of_day(day: Day, p: dict, variant: str) -> tuple[Setup | None, Day | None, str]:
    """First entry across both directions. Returns (setup, oriented day, note)."""
    lo = find_entry(day, p, variant)
    md = day.mirror()
    sh = find_entry(md, p, variant)
    if sh is not None:
        sh.side = -1
    if lo is None and sh is None:
        return None, None, "none"
    if lo is not None and sh is not None:
        if lo.entry_t == sh.entry_t:
            return None, None, "tie"
        return (lo, day, "long") if lo.entry_t < sh.entry_t else (sh, md, "short")
    return (lo, day, "long") if lo is not None else (sh, md, "short")
