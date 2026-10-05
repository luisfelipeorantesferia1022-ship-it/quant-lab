"""
Can the lab say YES? And does it say NO for the right reasons?

test_smoke.py proves the engine rejects data with no edge. That is half a
validation. A harness that can never pass is indistinguishable from one that
is broken, and a negative result from it means nothing (crypto project,
PROJECT_SYNTHESIS.md section 6, rule 5: "a test that cannot fail is not a
test"). So this suite plants edges of known size in a synthetic stock panel
and checks every branch of the gate:

    A  real edge, cheap to trade            -> PASS   (rule alone and with the meta-model)
    B  no edge                              -> FAIL
    C  real edge, costs larger than it      -> FAIL on costs, while zero-cost shows the signal
    D  no edge, strongly rising market,
       always-long rule                     -> gross looks great, hedged net FAILS
    E  ledger: unregistered variant refused, params must match, one holdout per
       hypothesis, tampering detected
    F  holdout lock: research phase cannot see holdout rows
    G  calibration: on 12 no-edge panels the t-stat has sd ~1 and the gate
       passes at most once (the false-positive rate is what it claims)

Run:  py tests\\test_research.py      (prints each verdict)
      py -m pytest tests\\test_research.py -q
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from quantsys.labeling import cusum_filter, ewma_volatility          # noqa: E402
from quantsys.models.meta_engine import RuleMetaEngine               # noqa: E402
from quantsys.research import Events, Experiment, TrialLedger, report  # noqa: E402
from quantsys.research.config import load_config                     # noqa: E402
from quantsys.research.costs import corwin_schultz_series            # noqa: E402
from quantsys.research.events import basket_returns, label_events    # noqa: E402
from quantsys.research.ledger import LedgerError                     # noqa: E402
from quantsys.research.store import PriceStore                       # noqa: E402

VERBOSE = __name__ == "__main__"
CFG = load_config()


# --------------------------------------------------------------------------- #
# A synthetic stock panel with an edge of known size
# --------------------------------------------------------------------------- #


def synth_panel(n_tickers=25, n_days=1500, edge=0.0, drift=0.0003, seed=0):
    """Daily closes. r[i,t] = beta_i * m[t] + edge * idio_vol * s[i,t-1] + eps.

    s is an AR(1) signal (phi 0.9) that the rule can observe, so `edge` is
    the predictable share of tomorrow's idiosyncratic move, in its own sd.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    m = rng.normal(drift, 0.01, n_days)
    closes, sigs = {}, {}
    for i in range(n_tickers):
        beta = rng.uniform(0.7, 1.3)
        ivol = 0.015
        s = np.zeros(n_days)
        z = rng.standard_normal(n_days)
        for t in range(1, n_days):
            s[t] = 0.9 * s[t - 1] + np.sqrt(1 - 0.81) * z[t]
        eps = rng.normal(0.0, ivol, n_days)
        r = beta * m + eps
        r[1:] += edge * ivol * s[:-1]
        name = f"S{i:02d}"
        closes[name] = pd.Series(100 * np.exp(np.cumsum(r)), index=dates)
        sigs[name] = pd.Series(s, index=dates)
    return pd.DataFrame(closes), pd.DataFrame(sigs)


def build_events(closes, sigs, cost_rt, rule="signal", seed=1):
    rng = np.random.default_rng(seed)
    rets, t1s, groups, sides, Xs = [], [], [], [], []
    for name in closes.columns:
        c = closes[name]
        vol = ewma_volatility(c, span=50, horizon=pd.Timedelta(days=5))
        t_ev = cusum_filter(c, threshold=vol * 0.5)
        lab = label_events(c, t_ev, vol, pt_sl=(1.0, 1.0), max_hold=pd.Timedelta(days=10))
        if lab.empty:
            continue
        s0 = sigs[name].reindex(lab.index)
        side = np.sign(s0) if rule == "signal" else pd.Series(1.0, index=lab.index)
        X = pd.DataFrame({"sig": s0.to_numpy(), "noise1": rng.standard_normal(len(lab)),
                          "noise2": rng.standard_normal(len(lab))}, index=lab.index)
        rets.append(lab["ret"]); t1s.append(lab["t1"])
        groups.append(pd.Series(name, index=lab.index)); sides.append(side); Xs.append(X)
    ret = pd.concat(rets); t1 = pd.concat(t1s)
    bench = pd.Series(basket_returns(closes, ret.index, pd.DatetimeIndex(t1)), index=ret.index)
    return Events(ret=ret, t1=t1, bench=bench, cost=pd.Series(cost_rt, index=ret.index),
                  group=pd.concat(groups), side=pd.concat(sides), X=pd.concat(Xs))


# --------------------------------------------------------------------------- #
# A throwaway ledger with every test variant registered
# --------------------------------------------------------------------------- #


def tmp_ledger(variants: dict[str, dict]) -> TrialLedger:
    d = pathlib.Path(tempfile.mkdtemp())
    prereg = {"hypotheses": {"T": {"variants": {k: {"params": v} for k, v in variants.items()}}}}
    (d / "prereg.json").write_text(json.dumps(prereg))
    return TrialLedger(d / "trials.jsonl", d / "prereg.json")


def run_rule(ev, variant, params, ledger):
    res = Experiment("T", variant, params, ledger=ledger).run(ev)
    if VERBOSE:
        print(report(res, f"{variant} (rule alone)"))
    return res


def check_names(res):
    return {name: ok for name, _, _, ok in res["checks"]}


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_A_planted_edge_passes():
    closes, sigs = synth_panel(edge=0.15, seed=0)
    ev = build_events(closes, sigs, cost_rt=0.0010)
    led = tmp_ledger({"A.rule": {"edge": 0.15}, "A.meta": {"edge": 0.15}})
    res = run_rule(ev, "A.rule", {"edge": 0.15}, led)
    assert res["verdict"] == "PASS", res["checks"]

    exp = Experiment("T", "A.meta", {"edge": 0.15}, ledger=led)
    res2 = exp.run(ev, engine_factory=lambda: RuleMetaEngine(random_state=0))
    if VERBOSE:
        print(report(res2, "A.meta (rule + meta-model, CPCV)"))
    assert res2["verdict"] == "PASS", res2["checks"]
    # the hurdle must have risen: two trials are now on the ledger
    assert res2["n_trials"] >= 2


def test_B_no_edge_fails():
    closes, sigs = synth_panel(edge=0.0, seed=1)
    ev = build_events(closes, sigs, cost_rt=0.0010)
    led = tmp_ledger({"B.rule": {"edge": 0.0}})
    res = run_rule(ev, "B.rule", {"edge": 0.0}, led)
    assert res["verdict"] == "FAIL"


def test_G_null_calibration():
    """Under no edge, the clustered t must behave like N(0, 1) and the gate
    must almost never pass. If the clustering understated the standard error
    (labels overlapping across weeks), t would spread wider than 1 and false
    passes would pile up. 12 independent null panels, zero cost."""
    ts, passes = [], 0
    for seed in range(12):
        closes, sigs = synth_panel(edge=0.0, seed=100 + seed)
        ev = build_events(closes, sigs, cost_rt=0.0)
        led = tmp_ledger({"G.rule": {"seed": seed}})
        res = Experiment("T", "G.rule", {"seed": seed}, ledger=led, log=False).run(ev)
        ts.append(res["t_zero_cost"])
        passes += res["verdict"] == "PASS"
    sd = float(np.std(ts, ddof=1))
    if VERBOSE:
        print(f"   null t values: {np.round(ts, 2).tolist()}")
        print(f"   sd of t = {sd:.2f} (should be ~1), false passes = {passes}/12")
    assert 0.6 < sd < 1.5, sd
    assert passes <= 1


def test_C_edge_too_small_to_pay_fails_on_costs():
    closes, sigs = synth_panel(edge=0.10, seed=2)
    ev = build_events(closes, sigs, cost_rt=0.0200)        # 2% round trip
    led = tmp_ledger({"C.rule": {"edge": 0.10}})
    res = run_rule(ev, "C.rule", {"edge": 0.10}, led)
    assert res["verdict"] == "FAIL"
    assert res["t_zero_cost"] >= 2.0, "zero-cost should still show the signal"
    assert res["mean_net"] < res["mean_zero_cost"]
    assert not check_names(res)["net mean > 0"] or not check_names(res)["clustered t (net)"]


def test_D_drift_is_not_alpha():
    closes, sigs = synth_panel(edge=0.0, drift=0.0015, seed=3)
    ev = build_events(closes, sigs, cost_rt=0.0010, rule="always_long")
    led = tmp_ledger({"D.rule": {"drift": 0.0015}})
    res = run_rule(ev, "D.rule", {"drift": 0.0015}, led)
    assert res["t_gross"] > 2.0, "the unhedged long should look profitable"
    assert res["verdict"] == "FAIL", "and the hedged net must not"


def test_E_ledger_rules():
    led = tmp_ledger({"E.ok": {"a": 1}})
    closes, sigs = synth_panel(n_tickers=5, n_days=600, edge=0.0, seed=4)
    ev = build_events(closes, sigs, cost_rt=0.001)

    for bad in (lambda: Experiment("T", "E.unknown", {"a": 1}, ledger=led),
                lambda: Experiment("T", "E.ok", {"a": 2}, ledger=led),
                lambda: Experiment("T", "E.ok", {"a": 1}, phase="holdout", ledger=led)):
        try:
            bad()
            raise AssertionError("should have been refused")
        except LedgerError:
            pass

    res = Experiment("T", "E.x", {"a": 9}, exploratory=True, ledger=led).run(ev)
    assert res["verdict"] == "EXPLORATORY"
    Experiment("T", "E.ok", {"a": 1}, ledger=led).run(ev)
    h = Experiment("T", "E.ok", {"a": 1}, phase="holdout", ledger=led)
    h.run_holdout(ev, ev)
    try:
        Experiment("T", "E.ok", {"a": 1}, phase="holdout", ledger=led)
        raise AssertionError("second holdout should be refused")
    except LedgerError:
        pass
    assert len(led.research_trials()) == 2       # the exploratory one counts too
    ok, _ = led.verify()
    assert ok
    lines = led.path.read_text().splitlines()
    rec = json.loads(lines[1]); rec["mean_net"] = 0.5
    lines[1] = json.dumps(rec)
    led.path.write_text("\n".join(lines) + "\n")
    ok, bad_at = led.verify()
    assert not ok and bad_at == 1


def test_F_holdout_lock_and_costs():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "daily").mkdir()
    idx = pd.bdate_range("2024-06-03", "2025-06-30")
    rng = np.random.default_rng(5)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    spread = 0.002
    df = pd.DataFrame({"Open": c, "High": c * (1 + spread / 2 + np.abs(rng.normal(0, 0.004, len(idx)))),
                       "Low": c * (1 - spread / 2 - np.abs(rng.normal(0, 0.004, len(idx)))),
                       "Close": c, "Volume": 1e6}, index=idx.rename("Date"))
    df.to_csv(d / "daily" / "XYZ.csv")
    r = PriceStore("research", data_dir=d).load("XYZ")
    h = PriceStore("holdout", data_dir=d).load("XYZ")
    assert r.index.max() < pd.Timestamp(CFG["holdout_start"])
    assert h.index.max() >= pd.Timestamp(CFG["holdout_start"])
    cs = corwin_schultz_series(df["High"], df["Low"]).dropna()
    assert 0 < cs.mean() < 0.05


WIKI_FIXTURE = """
<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr>
<tr><td>AAA</td><td>A Co</td><td>Energy</td></tr>
<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td></tr>
<tr><td>CCC</td><td>C Co</td><td>Utilities</td></tr></table>
<table><thead>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th><th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr></thead>
<tr><td>March 1, 2020</td><td>CCC</td><td>C Co</td><td>DDD</td><td>D Co</td><td>x</td></tr>
<tr><td>June 1, 2015</td><td>DDD</td><td>D Co</td><td>EEE</td><td>E Co</td><td>x</td></tr>
<tr><td>January 5, 2012</td><td></td><td></td><td>FFF</td><td>F Co</td><td>x</td></tr>
</table>"""


def test_H_point_in_time_membership():
    try:
        import lxml  # noqa: F401  (pandas.read_html needs it)
    except ImportError:
        print("   SKIPPED: py -m pip install lxml")
        return
    from quantsys.research.universe import members_on, parse_wikipedia, reconstruct_membership
    current, changes = parse_wikipedia(WIKI_FIXTURE)
    assert "BRK-B" in set(current["ticker"])                 # Yahoo form
    m = reconstruct_membership(current["ticker"].tolist(), changes)
    assert members_on(m, "2010-01-01") == {"AAA", "BRK-B", "EEE", "FFF"}
    assert members_on(m, "2013-01-01") == {"AAA", "BRK-B", "EEE"}
    assert members_on(m, "2016-01-01") == {"AAA", "BRK-B", "DDD"}
    assert members_on(m, "2021-01-01") == {"AAA", "BRK-B", "CCC"}


def test_I_membership_from_snapshots():
    from quantsys.research.universe import members_on, membership_from_snapshots
    snaps = pd.DataFrame({"date": ["2010-01-04", "2012-03-01", "2015-06-01", "2018-01-02"],
                          "tickers": ["AAA,BBB,FB", "AAA,BBB,FB,BRK.B", "AAA,FB,BRK.B", "AAA,META,BRK.B,BBB"]})
    m = membership_from_snapshots(snaps)
    assert members_on(m, "2011-01-01") == {"AAA", "BBB", "FB"}
    assert members_on(m, "2013-01-01") == {"AAA", "BBB", "FB", "BRK-B"}
    assert members_on(m, "2016-01-01") == {"AAA", "FB", "BRK-B"}            # BBB out
    assert members_on(m, "2020-01-01") == {"AAA", "META", "BRK-B", "BBB"}   # BBB back, rename
    assert len(m[m.ticker == "BBB"]) == 2                                    # two intervals


if __name__ == "__main__":
    for fn in (test_A_planted_edge_passes, test_B_no_edge_fails,
               test_C_edge_too_small_to_pay_fails_on_costs, test_D_drift_is_not_alpha,
               test_E_ledger_rules, test_F_holdout_lock_and_costs, test_G_null_calibration,
               test_H_point_in_time_membership, test_I_membership_from_snapshots):
        print(f"\n### {fn.__name__}")
        fn()
        print(f"### {fn.__name__}: ok")
    print("\nALL RESEARCH TESTS PASSED")
