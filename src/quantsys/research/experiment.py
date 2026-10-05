"""
One harness for every hypothesis: CPCV, costs, benchmark, ledger, gate.

The bridge scripts each carried their own copy of the CPCV loop, their own
P&L arithmetic and their own verdict. Three copies meant three places for a
rule to be applied differently. Everything a hypothesis script now does is
build an `Events` table and call `Experiment.run`.

WHAT IS SCORED: NET, HEDGED P&L PER EVENT
-----------------------------------------
    gross   = position * ret                       what the bridge reported
    hedged  = position * (ret - bench)             market move removed
    net     = hedged - |position| * cost_rt        and costs charged

`bench` is the return of the equal-weight basket of the SAME universe over the
SAME [t0, t1] window. Subtracting it is not a statistical adjustment, it is a
trade you can actually do (short the basket against the position), and it is
what removes the drift that fooled bridge_daily.py and four crypto results.
Gross and zero-cost numbers are still printed: zero-cost answers "is there a
signal", net answers "does it pay", and the gap between them is the cost story.

THE GATE (thresholds in config/research.json, fixed before any real data)
--------
    1  mean net hedged P&L per traded event > 0
    2  clustered t of that mean (by calendar week) >= 2.0
    3  DSR >= 0.95, at the EFFECTIVE sample size, against a hurdle built from
       every trial in the ledger
    4  ESS >= 30 and >= 100 traded events
    5  no single ticker/pair > 25% of absolute net P&L
    6  the variant is pre-registered (exploratory runs cannot pass)
  and later, once, on data never used for any of the above:
    7  holdout: net mean > 0 and PSR(net) >= 0.90 at the holdout's ESS
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from quantsys.backtest import CombinatorialPurgedCV, sharpe_ratio
from quantsys.research.config import load_config
from quantsys.research.ledger import TrialLedger
from quantsys.research.stats import (
    clustered_t,
    effective_sample_size,
    psr_at,
    selection_hurdle,
    week_clusters,
)


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #


@dataclass
class Events:
    """Everything known about each event, aligned on one index (t0).

    ret    realized LONG return over [t0, t1] (triple-barrier, side = +1)
    t1     barrier-touch time
    bench  equal-weight basket return over the same [t0, t1]
    cost   round-trip cost as a fraction (both legs)
    group  ticker or pair id, for the concentration check
    side   rule direction (+1/-1); None means the engine learns direction
    X      features observable at t0; None for a pure rule test
    """
    ret: pd.Series
    t1: pd.Series
    bench: pd.Series
    cost: pd.Series
    group: pd.Series
    side: pd.Series | None = None
    X: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self._align()

    def _align(self):
        """Sort by t0 and make t0 unique.

        Pooled events from many tickers share timestamps. Purging, uniqueness
        and every reindex in the stack assume a unique, sorted t0, so duplicate
        starts are separated by whole nanoseconds in a stable order. This moves
        no event across a bar and changes no overlap that matters at daily
        resolution.
        """
        idx = pd.DatetimeIndex(self.ret.index)
        frame = pd.DataFrame({"ret": self.ret.to_numpy(), "t1": pd.DatetimeIndex(self.t1.to_numpy()),
                              "bench": self.bench.to_numpy(), "cost": self.cost.to_numpy(),
                              "group": self.group.to_numpy()}, index=idx)
        if self.side is not None:
            frame["side"] = self.side.to_numpy()
        xcols = []
        if self.X is not None:
            xcols = list(self.X.columns)
            for c in xcols:
                frame[f"__x_{c}"] = self.X[c].to_numpy()
        frame = frame.dropna(subset=["ret", "t1", "bench", "cost"])
        frame["__o"] = np.arange(len(frame))
        frame = frame.sort_values(["__o"]).sort_index(kind="stable")
        dup = frame.groupby(level=0).cumcount().to_numpy()
        frame.index = pd.DatetimeIndex(frame.index) + pd.to_timedelta(dup, unit="ns")
        # t1 must not precede its own (shifted) t0
        frame["t1"] = np.maximum(frame["t1"].to_numpy(), frame.index.to_numpy())
        self.ret = frame["ret"]
        self.t1 = frame["t1"]
        self.bench = frame["bench"]
        self.cost = frame["cost"]
        self.group = frame["group"]
        self.side = frame["side"] if "side" in frame else None
        self.X = (frame[[f"__x_{c}" for c in xcols]].set_axis(xcols, axis=1)
                  if xcols else None)

    def __len__(self):
        return len(self.ret)

    def slice(self, mask) -> "Events":
        m = np.asarray(mask, dtype=bool)
        return Events(self.ret[m], self.t1[m], self.bench[m], self.cost[m], self.group[m],
                      None if self.side is None else self.side[m],
                      None if self.X is None else self.X[m], dict(self.info))


# --------------------------------------------------------------------------- #
# P&L arithmetic
# --------------------------------------------------------------------------- #


def pnl_matrices(pos: np.ndarray, ev: Events) -> dict[str, np.ndarray]:
    """pos: (n_paths, n_events). Returns the four P&L views, same shape."""
    r = ev.ret.to_numpy()
    b = ev.bench.to_numpy()
    c = ev.cost.to_numpy()
    gross = pos * r
    hedged = pos * (r - b)
    net = hedged - np.abs(pos) * c
    long_only = np.abs(pos) * r          # same sizes, always long, unhedged
    return {"gross": gross, "hedged": hedged, "net": net, "long_only": long_only}


# --------------------------------------------------------------------------- #
# The experiment
# --------------------------------------------------------------------------- #


EngineFactory = Callable[[], object]


class Experiment:
    def __init__(self, hypothesis: str, variant: str, params: dict,
                 phase: str = "research", exploratory: bool = False,
                 data_fingerprint: str = "unknown", ledger: TrialLedger | None = None,
                 config: dict | None = None, log: bool = True):
        self.hypothesis = hypothesis
        self.variant = variant
        self.params = params
        self.phase = phase
        self.exploratory = exploratory
        self.fp = data_fingerprint
        self.ledger = ledger or TrialLedger()
        self.cfg = config or load_config()
        self.log = log
        self.ledger.check(hypothesis, variant, params, phase, exploratory)

    # ----------------------------------------------------------- positions
    def _rule_positions(self, ev: Events) -> np.ndarray:
        if ev.side is None:
            raise ValueError("A rule-only run needs Events.side.")
        return ev.side.to_numpy(np.float64)[None, :]

    def _cpcv_positions(self, ev: Events, engine_factory: EngineFactory) -> tuple[np.ndarray, list]:
        c = self.cfg["cpcv"]
        cv = CombinatorialPurgedCV(c["n_groups"], c["n_test_groups"], embargo_pct=c["embargo_pct"])
        n = len(ev)
        groups = cv.get_groups(n)
        pa = cv.path_assignments().set_index(["split", "group"])["path"]
        pos = np.zeros((cv.n_paths, n))
        skipped = []
        for split_no, (tr, te, combo) in enumerate(cv.split(ev.t1)):
            try:
                eng = engine_factory()
                if ev.side is None:
                    eng.fit(ev.X.iloc[tr], ev.ret.iloc[tr], ev.t1.iloc[tr])
                    out = eng.predict(ev.X.iloc[te])
                else:
                    eng.fit(ev.X.iloc[tr], ev.ret.iloc[tr], ev.t1.iloc[tr], ev.side.iloc[tr])
                    out = eng.predict(ev.X.iloc[te], ev.side.iloc[te])
                p = out["position"].to_numpy()
            except ValueError as exc:
                skipped.append((split_no, str(exc)))
                p = np.zeros(len(te))
            offset = 0
            for g in combo:
                m = len(groups[g])
                pos[pa.loc[(split_no, g)], groups[g]] = p[offset:offset + m]
                offset += m
        return pos, skipped

    # ------------------------------------------------------------- scoring
    def score(self, pos: np.ndarray, ev: Events) -> dict:
        g = self.cfg["gate"]
        m = pnl_matrices(pos, ev)
        traded = np.abs(pos).mean(axis=0) > 0
        n_traded = int(traded.sum())

        path_sr = {k: [sharpe_ratio(row) for row in v] for k, v in m.items()}
        best = int(np.nanargmax(path_sr["net"])) if len(path_sr["net"]) else 0

        ev_net = m["net"].mean(axis=0)          # each event's average across paths
        ev_hedged = m["hedged"].mean(axis=0)
        ev_gross = m["gross"].mean(axis=0)
        ev_long = m["long_only"].mean(axis=0)
        cl = week_clusters(ev.ret.index)

        def ct(x):
            return clustered_t(x[traded], cl[traded]) if n_traded >= 2 else (np.nan, np.nan, 0)

        mean_net, t_net, k = ct(ev_net)
        mean_zero, t_zero, _ = ct(ev_hedged)
        mean_gross, t_gross, _ = ct(ev_gross)
        mean_long, t_long, _ = ct(ev_long)

        ess_all = effective_sample_size(ev.t1)
        ess_traded = effective_sample_size(ev.t1[traded]) if n_traded else 0.0

        trial_srs = self.ledger.trial_srs() + [path_sr["net"][best]]
        sr0, n_trials, var_trials = selection_hurdle(trial_srs, path_sr["net"])
        dsr = psr_at(m["net"][best], sr0, ess_all)
        dsr_zero = psr_at(m["hedged"][best], sr0, ess_all)

        by_group = pd.Series(ev_net, index=ev.group.to_numpy()).groupby(level=0).sum()
        tot = float(by_group.abs().sum())
        top_share = float(by_group.abs().max() / tot) if tot > 0 else np.nan
        top_name = str(by_group.abs().idxmax()) if tot > 0 else None

        checks = [
            ("net mean > 0", mean_net, "> 0", bool(mean_net > 0)),
            ("clustered t (net)", t_net, f">= {g['min_clustered_t']}",
             bool(t_net >= g["min_clustered_t"])),
            ("DSR (net, at ESS)", dsr, f">= {g['min_dsr']}", bool(dsr >= g["min_dsr"])),
            ("ESS", ess_all, f">= {g['min_ess']}", bool(ess_all >= g["min_ess"])),
            ("traded events", n_traded, f">= {g['min_traded_events']}",
             bool(n_traded >= g["min_traded_events"])),
            ("top ticker share", top_share, f"<= {g['max_top_ticker_share']}",
             bool(top_share <= g["max_top_ticker_share"])),
            ("pre-registered", not self.exploratory, "True", not self.exploratory),
        ]
        passed = all(c[3] for c in checks)
        return {
            "n_events": len(ev), "n_traded": n_traded, "clusters": k,
            "ess": ess_all, "ess_traded": ess_traded,
            "mean_net": mean_net, "t_net": t_net,
            "mean_zero_cost": mean_zero, "t_zero_cost": t_zero,
            "mean_gross": mean_gross, "t_gross": t_gross,
            "mean_long_only": mean_long, "t_long_only": t_long,
            "mean_cost": float(np.mean(ev.cost.to_numpy()[traded])) if n_traded else np.nan,
            "path_sr_net": path_sr["net"], "best_path_sr": path_sr["net"][best],
            "sr0": sr0, "n_trials": n_trials, "var_trials": var_trials,
            "dsr": dsr, "dsr_zero_cost": dsr_zero,
            "top_ticker": top_name, "top_ticker_share": top_share,
            "checks": checks,
            "verdict": "EXPLORATORY" if self.exploratory else ("PASS" if passed else "FAIL"),
        }

    # ----------------------------------------------------------------- runs
    def run(self, ev: Events, engine_factory: EngineFactory | None = None) -> dict:
        """Research phase. engine_factory=None scores the rule alone."""
        if self.phase != "research":
            raise ValueError("Use run_holdout() for the holdout phase.")
        skipped = []
        if engine_factory is None:
            pos = self._rule_positions(ev)
        else:
            if ev.X is None:
                raise ValueError("An engine run needs Events.X.")
            pos, skipped = self._cpcv_positions(ev, engine_factory)
        res = self.score(pos, ev)
        res["skipped_splits"] = skipped
        res["mode"] = "rule" if engine_factory is None else "engine"
        self._record(res)
        return res

    def run_holdout(self, train: Events, test: Events,
                    engine_factory: EngineFactory | None = None) -> dict:
        """Fit once on all research events, score the holdout events once."""
        if self.phase != "holdout":
            raise ValueError("Experiment was not created with phase='holdout'.")
        if engine_factory is None:
            pos = self._rule_positions(test)
        else:
            eng = engine_factory()
            if train.side is None:
                eng.fit(train.X, train.ret, train.t1)
                pos = eng.predict(test.X)["position"].to_numpy()[None, :]
            else:
                eng.fit(train.X, train.ret, train.t1, train.side)
                pos = eng.predict(test.X, test.side)["position"].to_numpy()[None, :]
        m = pnl_matrices(pos, test)
        traded = np.abs(pos[0]) > 0
        cl = week_clusters(test.ret.index)
        mean_net, t_net, k = clustered_t(m["net"][0][traded], cl[traded])
        ess = effective_sample_size(test.t1)
        p = psr_at(m["net"][0], 0.0, ess)
        ok = bool(mean_net > 0 and p >= self.cfg["gate"]["holdout_min_psr"])
        res = {"n_events": len(test), "n_traded": int(traded.sum()), "ess": ess,
               "mean_net": mean_net, "t_net": t_net, "clusters": k, "psr_net": p,
               "mean_zero_cost": clustered_t(m["hedged"][0][traded], cl[traded])[0],
               "verdict": "PASS" if ok else "FAIL", "mode": "holdout"}
        self._record(res)
        return res

    # --------------------------------------------------------------- ledger
    def _record(self, res: dict) -> None:
        if not self.log:
            return
        keep = {k: v for k, v in res.items() if k not in ("checks", "path_sr_net")}
        keep = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in keep.items()}
        import platform
        import sklearn
        rec = {"hypothesis": self.hypothesis, "variant": self.variant,
               "params": self.params, "phase": self.phase,
               "exploratory": self.exploratory, "data_fp": self.fp,
               "env": {"python": platform.python_version(), "pandas": pd.__version__,
                       "numpy": np.__version__, "sklearn": sklearn.__version__},
               **keep}
        self.ledger.append(rec)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def report(res: dict, title: str = "") -> str:
    lines = ["=" * 78, f" {title}  ->  {res['verdict']}", "=" * 78]
    if res.get("mode") == "holdout":
        lines += [f"   holdout events {res['n_events']}, traded {res['n_traded']}, ESS {res['ess']:.1f}",
                  f"   net mean {res['mean_net']:+.4%}  t {res['t_net']:+.2f}  PSR {res['psr_net']:.3f}",
                  f"   zero-cost mean {res['mean_zero_cost']:+.4%}"]
        return "\n".join(lines)
    lines += [
        f"   events {res['n_events']}, traded {res['n_traded']}, week clusters {res['clusters']}, "
        f"ESS {res['ess']:.1f}",
        f"   {'per traded event':24}{'mean':>11}{'t':>8}",
        f"   {'gross (unhedged)':24}{res['mean_gross']:>+11.4%}{res['t_gross']:>+8.2f}",
        f"   {'always-long same size':24}{res['mean_long_only']:>+11.4%}{res['t_long_only']:>+8.2f}",
        f"   {'hedged, zero cost':24}{res['mean_zero_cost']:>+11.4%}{res['t_zero_cost']:>+8.2f}",
        f"   {'hedged, NET of costs':24}{res['mean_net']:>+11.4%}{res['t_net']:>+8.2f}   <- scored",
        f"   avg round-trip cost {res['mean_cost']:.4%}",
        f"   hurdle SR0 {res['sr0']:.4f} over {res['n_trials']} trials; best path SR {res['best_path_sr']:.4f}",
        f"   DSR net {res['dsr']:.3f}   (zero cost {res['dsr_zero_cost']:.3f})",
        f"   top contributor {res['top_ticker']} = {res['top_ticker_share']:.0%} of |net P&L|",
        "   gate:",
    ]
    for name, val, thr, ok in res["checks"]:
        v = f"{val:.4g}" if isinstance(val, (float, np.floating)) else str(val)
        lines.append(f"     [{'x' if ok else ' '}] {name:24} {v:>12}  {thr}")
    if res.get("skipped_splits"):
        lines.append(f"   skipped CPCV splits: {len(res['skipped_splits'])}")
    return "\n".join(lines)
