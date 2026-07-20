"""Tier 1 Macro Screener.

Daily pre-filter for the S&P 500: pure vectorized math, no ML, free yfinance data.
Regime-gates candidates on the SPY 20-day MA, filters by 14-day RSI extremes,
and ranks survivors by 20-day realized volatility (highest first).

Output: top-20 table to the terminal and the ticker list to watchlist.txt.

Usage:  py tier1_screener.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- parameters
LOOKBACK_PERIOD = "6mo"     # daily closes fetched per ticker
SPY_MA_WINDOW = 20          # regime filter: SPY vs 20-day MA
VOL_WINDOW = 20             # 20-day historical volatility (annualized, %)
RSI_WINDOW = 14             # Wilder RSI
RSI_OVERSOLD = 35.0         # bullish regime: primed-for-bounce threshold
RSI_OVERBOUGHT = 65.0       # bearish regime: primed-for-drop threshold
TOP_N = 20
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WATCHLIST_PATH = Path(__file__).with_name("watchlist.txt")
TRADING_DAYS = 252


# ---------------------------------------------------------------- universe
def fetch_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia.

    Yahoo uses '-' where the index uses '.' for share classes (BRK.B -> BRK-B).
    """
    resp = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    table = pd.read_html(io.StringIO(resp.text))[0]
    tickers = table["Symbol"].str.replace(".", "-", regex=False).str.strip()
    return sorted(tickers.unique().tolist())


# ---------------------------------------------------------------- indicators
def annualized_volatility(closes: pd.DataFrame, window: int = VOL_WINDOW) -> pd.DataFrame:
    """Rolling annualized volatility (%) from daily log returns, whole universe at once."""
    log_ret = np.log(closes / closes.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(TRADING_DAYS) * 100.0


def wilder_rsi(closes: pd.DataFrame, window: int = RSI_WINDOW) -> pd.DataFrame:
    """Wilder-smoothed RSI computed column-wise across the universe."""
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 -> pure uptrend -> RSI 100 (rs is inf, formula already yields 100
    # except 0/0, which means a flat series -> neutral 50)
    return rsi.where(~(avg_gain.eq(0) & avg_loss.eq(0)), 50.0)


# ---------------------------------------------------------------- screen
def run_screen() -> pd.DataFrame:
    print(f"[1/4] Fetching S&P 500 universe from Wikipedia ...")
    tickers = fetch_sp500_tickers()
    print(f"      {len(tickers)} constituents found.")

    print(f"[2/4] Downloading {LOOKBACK_PERIOD} of daily closes for universe + SPY ...")
    raw = yf.download(
        tickers + ["SPY"],
        period=LOOKBACK_PERIOD,
        interval="1d",
        auto_adjust=True,
        group_by="column",
        threads=True,
        progress=False,
    )
    closes = raw["Close"].sort_index()
    # Drop names without enough history for the longest indicator window.
    min_obs = max(SPY_MA_WINDOW, VOL_WINDOW, RSI_WINDOW) + 1
    closes = closes.dropna(axis=1, thresh=min_obs)
    if "SPY" not in closes.columns:
        sys.exit("FATAL: SPY data missing — cannot establish market regime.")
    spy = closes.pop("SPY")
    print(f"      {closes.shape[1]} tickers with usable history "
          f"({closes.index[0].date()} -> {closes.index[-1].date()}).")

    # -- SPY regime -----------------------------------------------------------
    spy_ma = spy.rolling(SPY_MA_WINDOW).mean()
    bullish = bool(spy.iloc[-1] > spy_ma.iloc[-1])
    regime = "BULLISH" if bullish else "BEARISH"
    print(f"[3/4] SPY regime: {regime}  "
          f"(SPY {spy.iloc[-1]:.2f} vs {SPY_MA_WINDOW}d MA {spy_ma.iloc[-1]:.2f})")

    # -- vectorized indicators ------------------------------------------------
    vol = annualized_volatility(closes).iloc[-1]
    rsi = wilder_rsi(closes).iloc[-1]

    snapshot = pd.DataFrame({"Volatility_%": vol, "RSI_14": rsi}).dropna()

    # -- regime-conditional RSI filter ---------------------------------------
    if bullish:
        mask = snapshot["RSI_14"] < RSI_OVERSOLD
        direction = "LONG (bounce)"
    else:
        mask = snapshot["RSI_14"] > RSI_OVERBOUGHT
        direction = "SHORT (drop)"
    survivors = snapshot[mask].copy()
    survivors["Direction"] = direction
    print(f"[4/4] RSI filter ({'RSI < ' + str(RSI_OVERSOLD) if bullish else 'RSI > ' + str(RSI_OVERBOUGHT)}): "
          f"{len(survivors)} candidates survive.")

    # -- rank by volatility, highest first -----------------------------------
    ranked = survivors.sort_values("Volatility_%", ascending=False).head(TOP_N)
    ranked.index.name = "Ticker"
    return ranked


def main() -> None:
    ranked = run_screen()

    if ranked.empty:
        print("\nNo candidates passed the filter today. watchlist.txt not written.")
        return

    out = ranked.reset_index()
    out.insert(0, "Rank", range(1, len(out) + 1))
    print("\n=== TIER 1 WATCHLIST ===")
    print(
        out.to_string(
            index=False,
            formatters={"Volatility_%": "{:8.2f}".format, "RSI_14": "{:6.2f}".format},
        )
    )

    WATCHLIST_PATH.write_text("\n".join(out["Ticker"]) + "\n", encoding="utf-8")
    print(f"\nSaved {len(out)} tickers to {WATCHLIST_PATH}")


if __name__ == "__main__":
    main()
