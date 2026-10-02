"""
WEIGHTED BRIDGE — the same test as bridge_daily.py, done correctly.

Two changes, both from AFML Ch. 4:

  1. TRAINING   Both models are fitted with uniqueness-based sample weights,
                so a cluster of 80 overlapping labels stops acting like 80
                independent training rows.

  2. INFERENCE  PSR and DSR are evaluated against the EFFECTIVE SAMPLE SIZE
                (sum of average uniqueness) instead of the raw label count.
                This is the formal version of the divide-by-overlap heuristic
                in bridge_audit.py.

Runs the original unweighted engine alongside, so you can see exactly what the
weighting changes.

    py bridge_weighted.py
    py bridge_weighted.py SPY QQQ IWM
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

import bridge_daily as B
from quantsys.backtest import (
    CombinatorialPurgedCV,
    expected_max_sharpe,
    sharpe_ratio,
)
from quantsys.labeling.uniqueness import average_uniqueness
from quantsys.models import AlphaEngine, WeightedAlphaEngine


def psr(returns: np.ndarray, benchmark: float, t: float) -> float:
    """PSR with an explicit sample size, so we can pass an effective one."""
    r = np.asarray(returns, np.float64)
    r = r[~np.isnan(r)]
    if len(r) < 4 or t < 2:
        return np.nan
    sr = sharpe_ratio(r)
    c = r - r.mean()
    sd = c.std(ddof=0)
    if sd == 0:
        return np.nan
    g3 = float((c ** 3).mean() / sd ** 3)
    g4 = float((c ** 4).mean() / sd ** 4)
    var = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2) / (t - 1)
    return np.nan if var <= 0 else float(norm.cdf((sr - benchmark) / np.sqrt(var)))


def run(engine_cls, X, ret, t1, cv, groups, pa, label):
    chunks, split_srs, vetoes, esses = {}, [], [], []
    for split_no, (tr, te, combo) in enumerate(cv.split(t1)):
        r_te = ret.iloc[te].to_numpy()
        try:
            eng = engine_cls(random_state=B.SEED).fit(X.iloc[tr], ret.iloc[tr], t1.iloc[tr])
            out = eng.predict(X.iloc[te])
            pnl = out["position"].to_numpy() * r_te
            vetoes.append(float((out["size"] == 0).mean()))
            if getattr(eng, "ess_", None) is not None:
                esses.append(eng.ess_)
        except ValueError as exc:
            print(f"      [{label}] split {split_no} skipped: {exc}")
            pnl = np.zeros(len(te))
            vetoes.append(1.0)
        split_srs.append(sharpe_ratio(pnl))
        offset = 0
        for g in combo:
            m = len(groups[g])
            chunks[(pa.loc[(split_no, g)], g)] = pnl[offset:offset + m]
            offset += m

    paths = [np.concatenate([chunks[(p, g)] for g in range(B.N_GROUPS)])
             for p in range(cv.n_paths)]
    return paths, np.array([sharpe_ratio(p) for p in paths]), split_srs, vetoes, esses


def main() -> None:
    tickers = B.load_tickers()
    print(f"[1/4] Downloading {B.HISTORY} daily bars for {len(tickers)} names ...")
    raw = yf.download(tickers, period=B.HISTORY, interval="1d", auto_adjust=True,
                      group_by="column", threads=True, progress=False)
    closes = raw["Close"].sort_index()
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(tickers[0])

    print("[2/4] Labeling ...")
    Xs, Ls = [], []
    for t in closes.columns:
        built = B.build_events_for(t, closes[t])
        if built is None:
            continue
        Xs.append(built[0])
        Ls.append(built[1])
    X = pd.concat(Xs).sort_index()
    L = pd.concat(Ls).sort_index()
    X.pop("ticker")
    ret, t1 = L["ret"], L["t1"]

    order = np.argsort(pd.DatetimeIndex(X.index).asi8, kind="stable")
    X, ret, t1 = X.iloc[order], ret.iloc[order], t1.iloc[order]

    # ------------------------------------------------------------ uniqueness
    print("[3/4] Measuring label uniqueness ...")
    u = average_uniqueness(t1)
    n, ess = len(X), float(u.sum())
    print(f"      raw labels                 : {n}")
    print(f"      mean average-uniqueness    : {u.mean():.4f}")
    print(f"      EFFECTIVE SAMPLE SIZE      : {ess:.1f}")
    print(f"      each label is worth        : {ess / n:.4f} of an observation")
    print(f"      standard errors were understated by ~{np.sqrt(n / ess):.1f}x")

    # ------------------------------------------------------------------ runs
    print("[4/4] Running both engines under CPCV ...")
    cv = CombinatorialPurgedCV(B.N_GROUPS, B.K_TEST, embargo_pct=B.EMBARGO)
    groups, pa = cv.get_groups(n), cv.path_assignments().set_index(["split", "group"])["path"]

    u_paths, u_srs, u_splits, u_veto, _ = run(AlphaEngine, X, ret, t1, cv, groups, pa, "plain")
    w_paths, w_srs, w_splits, w_veto, w_ess = run(WeightedAlphaEngine, X, ret, t1, cv, groups, pa, "weighted")

    print("\n" + "=" * 78)
    print(" HEAD TO HEAD")
    print("=" * 78)
    print(f"{'':28}{'UNWEIGHTED':>14}{'WEIGHTED':>14}")
    print(f"{'  mean path Sharpe':28}{u_srs.mean():>14.4f}{w_srs.mean():>14.4f}")
    print(f"{'  best path Sharpe':28}{u_srs.max():>14.4f}{w_srs.max():>14.4f}")
    print(f"{'  avg veto rate':28}{np.mean(u_veto):>13.0%}{np.mean(w_veto):>14.0%}")
    if w_ess:
        print(f"{'  mean train-fold ESS':28}{'-':>14}{np.mean(w_ess):>14.1f}")

    print("\n" + "=" * 78)
    print(" THE VERDICT, AT BOTH SAMPLE SIZES")
    print("=" * 78)
    for name, paths, srs, splits in (("UNWEIGHTED", u_paths, u_srs, u_splits),
                                     ("WEIGHTED", w_paths, w_srs, w_splits)):
        best = int(np.argmax(srs))
        r = paths[best]
        sr0 = expected_max_sharpe(len(splits), np.var(splits, ddof=1))
        print(f"\n   {name}   best path SR = {srs[best]:.4f},  hurdle SR0 = {sr0:.4f}")
        print(f"      PSR  @ T={n:<5} : {psr(r, 0.0, n):.3f}      "
              f"PSR  @ ESS={ess:<6.1f} : {psr(r, 0.0, ess):.3f}")
        print(f"      DSR  @ T={n:<5} : {psr(r, sr0, n):.3f}      "
              f"DSR  @ ESS={ess:<6.1f} : {psr(r, sr0, ess):.3f}   <- honest")

    print("\n" + "=" * 78)
    print(" The left column is what bridge_daily.py reported. The right column")
    print(" is what the evidence actually supports. Use the right column.")
    print("=" * 78)


if __name__ == "__main__":
    main()
