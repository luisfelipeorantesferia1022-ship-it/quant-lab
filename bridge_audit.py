"""
BRIDGE AUDIT — attack the DSR = 1.000 result until it breaks or survives.

A high DSR is not a green light. This repo's own rule is that a suspiciously
good number means look for the leak. This script runs three attacks on the
exact same events bridge_daily.py used.

    py bridge_audit.py

ATTACK 1 — IS IT JUST BETA?
    Symmetric triple barriers on a rising market produce more winners than
    losers no matter what you do. If the model simply learns "predict up",
    it earns the market's drift and calls it alpha. We benchmark the engine
    against always-long, always-short, and randomised-side on identical
    events. If the engine cannot beat always-long, it has found nothing.

ATTACK 2 — IS THE SIGNIFICANCE REAL?
    PSR and DSR divide by sqrt(T-1) and assume T INDEPENDENT observations.
    With ~80x label overlap, 2898 events do not carry 2898 observations
    worth of information. We recompute PSR against an overlap-adjusted T.
    This alone usually decides the question.

ATTACK 3 — IS THE HURDLE HONEST?
    DSR's hurdle SR0 grows with the VARIANCE of your trial Sharpes. Paths
    that all measure the same drift agree closely, variance collapses, the
    hurdle collapses with it, and everything clears a bar that is on the
    floor. We report the hurdle against a wider, more honest trial set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf                                              # noqa: F401
from scipy.stats import norm

import bridge_daily as B
from quantsys.backtest import (
    CombinatorialPurgedCV,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)
from quantsys.models import AlphaEngine

N_RANDOM = 200


def psr_with_T(returns: np.ndarray, sr_benchmark: float, t_eff: float) -> float:
    """PSR, but with the sample size replaced by an effective one."""
    r = np.asarray(returns, np.float64)
    r = r[~np.isnan(r)]
    sr = sharpe_ratio(r)
    c = r - r.mean()
    sd = c.std(ddof=0)
    if sd == 0 or t_eff < 2:
        return np.nan
    g3 = float((c ** 3).mean() / sd ** 3)
    g4 = float((c ** 4).mean() / sd ** 4)
    var_sr = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2) / (t_eff - 1)
    if var_sr <= 0:
        return np.nan
    return float(norm.cdf((sr - sr_benchmark) / np.sqrt(var_sr)))


def main() -> None:
    tickers = B.load_tickers()
    print(f"Rebuilding the exact events bridge_daily used ({len(tickers)} names)\n")
    raw = yf.download(tickers, period=B.HISTORY, interval="1d", auto_adjust=True,
                      group_by="column", threads=True, progress=False)
    closes = raw["Close"].sort_index()
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(tickers[0])

    X_parts, L_parts = [], []
    for t in closes.columns:
        built = B.build_events_for(t, closes[t])
        if built is None:
            continue
        Xi, Li = built
        X_parts.append(Xi)
        L_parts.append(Li)

    X = pd.concat(X_parts).sort_index()
    L = pd.concat(L_parts).sort_index()
    X.pop("ticker")
    ret, t1 = L["ret"], L["t1"]

    t0i = pd.DatetimeIndex(X.index).asi8
    t1i = pd.DatetimeIndex(t1).asi8
    order = np.argsort(t0i, kind="stable")
    t0i, t1i = t0i[order], t1i[order]
    X, ret, t1 = X.iloc[order], ret.iloc[order], t1.iloc[order]

    overlap = sum(((t0i <= t1i[i]) & (t1i >= t0i[i])).sum() - 1
                  for i in range(len(t0i))) / len(t0i)
    n = len(X)
    t_eff = n / (1 + overlap)

    # ------------------------------------------------------------ run engine
    cv = CombinatorialPurgedCV(B.N_GROUPS, B.K_TEST, embargo_pct=B.EMBARGO)
    groups = cv.get_groups(n)
    pa = cv.path_assignments().set_index(["split", "group"])["path"]

    eng_chunks, long_chunks, rnd_chunks = {}, {}, {}
    split_sharpes, long_frac = [], []
    rng = np.random.default_rng(0)

    for split_no, (tr, te, combo) in enumerate(cv.split(t1)):
        r_te = ret.iloc[te].to_numpy()
        try:
            engine = AlphaEngine(random_state=B.SEED).fit(
                X.iloc[tr], ret.iloc[tr], t1.iloc[tr])
            out = engine.predict(X.iloc[te])
            pnl = out["position"].to_numpy() * r_te
            long_frac.append(float((out["side"] > 0).mean()))
            sizes = out["size"].to_numpy()
        except ValueError:
            pnl = np.zeros(len(te))
            sizes = np.zeros(len(te))
            long_frac.append(np.nan)

        split_sharpes.append(sharpe_ratio(pnl))
        # benchmark: identical SIZES, but side forced long / randomised
        long_pnl = sizes * r_te
        rnd_pnl = rng.choice([-1.0, 1.0], len(te)) * sizes * r_te

        offset = 0
        for g in combo:
            m = len(groups[g])
            key = (pa.loc[(split_no, g)], g)
            eng_chunks[key] = pnl[offset:offset + m]
            long_chunks[key] = long_pnl[offset:offset + m]
            rnd_chunks[key] = rnd_pnl[offset:offset + m]
            offset += m

    def stitch(chunks):
        return [np.concatenate([chunks[(p, g)] for g in range(B.N_GROUPS)])
                for p in range(cv.n_paths)]

    eng_paths, long_paths, rnd_paths = stitch(eng_chunks), stitch(long_chunks), stitch(rnd_chunks)
    eng_srs = np.array([sharpe_ratio(r) for r in eng_paths])
    long_srs = np.array([sharpe_ratio(r) for r in long_paths])
    rnd_srs = np.array([sharpe_ratio(r) for r in rnd_paths])
    best = int(np.argmax(eng_srs))

    # ============================================================== ATTACK 1
    print("=" * 78)
    print(" ATTACK 1 — is it just beta?")
    print("=" * 78)
    print(f"   share of signals that were LONG : {np.nanmean(long_frac):.1%}")
    print(f"   base rate of positive returns   : {(ret > 0).mean():.1%}")
    print(f"   raw event returns, Sharpe       : {sharpe_ratio(ret.to_numpy()):.4f}  (pure drift)")
    print()
    print(f"   ENGINE      mean path Sharpe    : {eng_srs.mean():.4f}   {np.round(eng_srs,4).tolist()}")
    print(f"   ALWAYS LONG mean path Sharpe    : {long_srs.mean():.4f}   {np.round(long_srs,4).tolist()}")
    print(f"   RANDOM SIDE mean path Sharpe    : {rnd_srs.mean():.4f}")

    edge = eng_srs.mean() - long_srs.mean()
    print(f"\n   engine minus always-long        : {edge:+.4f}")
    if edge <= 0.01:
        print("   -> The engine is NOT beating a naive long. Whatever it earned,")
        print("      it earned by being long in a market that went up. That is")
        print("      beta. You do not need a dual-model ML engine for beta.")
    else:
        print("   -> The engine adds something over a naive long. Keep going,")
        print("      but Attack 2 still has to pass.")

    # ============================================================== ATTACK 2
    print("\n" + "=" * 78)
    print(" ATTACK 2 — is the significance real, or manufactured by overlap?")
    print("=" * 78)
    r_best = eng_paths[best]
    dsr_naive, sr0 = deflated_sharpe_ratio(r_best, split_sharpes)
    psr_naive = probabilistic_sharpe_ratio(r_best, 0.0)
    psr_adj = psr_with_T(r_best, 0.0, t_eff)
    dsr_adj = psr_with_T(r_best, sr0, t_eff)

    print(f"   events claimed                  : {n}")
    print(f"   avg overlapping labels          : {overlap:.1f}")
    print(f"   overlap-adjusted T              : ~{t_eff:.0f}")
    print(f"   standard error understated by   : ~{np.sqrt(n / t_eff):.1f}x")
    print()
    print(f"   PSR using T = {n:<6}          : {psr_naive:.3f}")
    print(f"   PSR using T = {t_eff:<6.0f}          : {psr_adj:.3f}   <- honest")
    print(f"   DSR using T = {n:<6}          : {dsr_naive:.3f}")
    print(f"   DSR using T = {t_eff:<6.0f}          : {dsr_adj:.3f}   <- honest")

    if not np.isnan(dsr_adj) and dsr_adj < 0.95:
        print("\n   -> The result does NOT survive the overlap correction. The")
        print("      original 1.000 came from counting 80x-overlapping labels as")
        print("      independent evidence. It was arithmetic, not alpha.")

    # ============================================================== ATTACK 3
    print("\n" + "=" * 78)
    print(" ATTACK 3 — is the DSR hurdle honest?")
    print("=" * 78)
    wide = np.concatenate([split_sharpes, long_srs, rnd_srs])
    sr0_wide = expected_max_sharpe(len(wide), wide.var(ddof=1))
    print(f"   hurdle from {len(split_sharpes)} same-config splits : SR0 = {sr0:.4f}")
    print(f"   hurdle from {len(wide)} varied trials       : SR0 = {sr0_wide:.4f}")
    print(f"   best engine path Sharpe             : {eng_srs[best]:.4f}")
    print(f"\n   DSR vs the wider hurdle, adjusted T : "
          f"{psr_with_T(r_best, sr0_wide, t_eff):.3f}")
    print("\n   The 15 CPCV splits are ONE configuration measured 15 ways, not 15")
    print("   independent trials. They agree with each other, variance collapses,")
    print("   and the hurdle lands near zero. Every knob you have changed across")
    print("   every run today belongs in that trial count.")

    print("\n" + "=" * 78)
    print(" Trials logged so far today: screener defaults, bridge defaults.")
    print(" Write down every variant you run. That log IS the DSR denominator.")
    print("=" * 78)


if __name__ == "__main__":
    main()
