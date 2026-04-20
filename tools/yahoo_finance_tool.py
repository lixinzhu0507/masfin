"""
Yahoo Finance tools — wraps yfinance for use inside CrewAI agents.

Bias-prevention rules enforced here:
- All data windows end at T-1 (yesterday's close).  Today's data is NEVER used.
- Beta / Alpha computed over a fixed 60-day lookback against SPY.
- Maximum 15 features per stock (MASFIN paper § 3.3 overfitting constraint).
"""

import time
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from crewai.tools import tool

warnings.filterwarnings("ignore")

# ── helpers ──────────────────────────────────────────────────────────────────

def _yesterday() -> str:
    """Return ISO date string for yesterday (T-1 cutoff)."""
    return (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d")


def _date_n_days_ago(n: int) -> str:
    return (datetime.today() - timedelta(days=n)).strftime("%Y-%m-%d")


def _rsi(series: pd.Series, period: int = 14) -> float:
    """Compute RSI-{period} on a price series.  Returns the latest value."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    return float(rsi_series.iloc[-1]) if not rsi_series.empty else np.nan


def _max_drawdown(prices: pd.Series) -> float:
    """Maximum drawdown over the full supplied window."""
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    return float(drawdown.min())


def _sortino(returns: pd.Series) -> float:
    """Annualised Sortino ratio (risk-free = 0)."""
    mean_r = returns.mean() * 252
    downside = returns[returns < 0].std() * np.sqrt(252)
    return float(mean_r / downside) if downside != 0 else np.nan


# ── public API ────────────────────────────────────────────────────────────────

def get_price_history(ticker: str, days: int = 60) -> pd.DataFrame:
    """
    Fetch OHLCV for *ticker* over the past *days* calendar days,
    ending yesterday (T-1 bias guard).
    Returns a DataFrame indexed by Date.
    """
    end = _yesterday()
    start = _date_n_days_ago(days + 5)   # +5 to handle weekends / holidays
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return df
    # Trim to exactly *days* trading days from the end
    return df.tail(days)


def get_financial_metrics(tickers: list) -> pd.DataFrame:
    """
    Compute all MASFIN Table-2 metrics for a list of tickers.
    SPY is used as market benchmark for Beta / Alpha.
    Returns a DataFrame with one row per ticker (max 15 features).

    Features (15 total):
      1.  ret_21d        – 21-day return
      2.  ret_5d         – 5-day return
      3.  momentum_21d   – same as ret_21d (momentum proxy)
      4.  volatility     – annualised daily-return std dev
      5.  max_drawdown   – worst drawdown over 21-day window
      6.  sharpe         – annualised Sharpe (rf=0)
      7.  sortino        – annualised Sortino (rf=0)
      8.  beta           – 60-day OLS beta vs SPY
      9.  alpha          – annualised alpha vs SPY
      10. rsi_14         – RSI-14 on close prices
      11. z_score_5d     – cross-sectional Z-score of 5-day return
      12. volume_trend   – 5-day avg volume / 20-day avg volume
      13. price_vs_ma5   – (close - 5d MA) / 5d MA
      14. global_mean_benchmark – average normalised metric score
      15. sector         – GICS sector from yfinance info
    """
    end = _yesterday()
    start = _date_n_days_ago(75)   # 60-day Beta window + buffer

    all_tickers = list(set(tickers + ["SPY"]))
    raw = yf.download(all_tickers, start=start, end=end,
                      progress=False, auto_adjust=True)

    # yfinance returns MultiIndex columns when >1 ticker
    if isinstance(raw.columns, pd.MultiIndex):
        close_all = raw["Close"]
        volume_all = raw["Volume"]
    else:
        # Single ticker edge-case (shouldn't normally happen)
        close_all = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
        volume_all = raw[["Volume"]].rename(columns={"Volume": all_tickers[0]})

    spy_close = close_all["SPY"].dropna()
    spy_ret = spy_close.pct_change().dropna()

    records = []
    for ticker in tickers:
        try:
            if ticker not in close_all.columns:
                continue
            prices = close_all[ticker].dropna()
            if len(prices) < 22:
                continue
            vol = volume_all[ticker].dropna() if ticker in volume_all.columns else pd.Series(dtype=float)

            ret = prices.pct_change().dropna()

            # 1-3  Returns / momentum
            ret_21d = float((prices.iloc[-1] / prices.iloc[-22] - 1) * 100) if len(prices) >= 22 else np.nan
            ret_5d  = float((prices.iloc[-1] / prices.iloc[-6]  - 1) * 100) if len(prices) >= 6  else np.nan

            # 4  Volatility
            volatility = float(ret.std() * np.sqrt(252) * 100)

            # 5  Max drawdown (21-day window)
            mdd = _max_drawdown(prices.tail(21)) * 100

            # 6  Sharpe
            mean_ret = ret.mean() * 252
            sharpe = float(mean_ret / (ret.std() * np.sqrt(252))) if ret.std() != 0 else np.nan

            # 7  Sortino
            sortino = _sortino(ret)

            # 8-9  Beta / Alpha (60-day OLS vs SPY)
            common_idx = ret.index.intersection(spy_ret.index)
            beta, alpha = np.nan, np.nan
            if len(common_idx) >= 20:
                y = ret.loc[common_idx].tail(60).values
                x = spy_ret.loc[common_idx].tail(60).values
                if len(x) >= 20:
                    cov = np.cov(y, x)
                    beta  = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] != 0 else np.nan
                    alpha = float((mean_ret - beta * spy_ret.mean() * 252) * 100)

            # 10  RSI-14
            rsi = _rsi(prices)

            # 11  5-day Z-score (placeholder; cross-sectional normalise later)
            z_score_5d = ret_5d  # will be normalised below

            # 12  Volume trend
            vol_trend = np.nan
            if len(vol) >= 20:
                vol_trend = float(vol.tail(5).mean() / vol.tail(20).mean())

            # 13  Price vs 5-day MA
            price_vs_ma5 = np.nan
            if len(prices) >= 5:
                ma5 = prices.tail(5).mean()
                price_vs_ma5 = float((prices.iloc[-1] - ma5) / ma5 * 100)

            # 15  Sector (free yfinance info call — cached)
            try:
                info = yf.Ticker(ticker).info
                sector = info.get("sector", "Unknown")
            except Exception:
                sector = "Unknown"
            time.sleep(0.1)   # gentle throttle

            records.append({
                "ticker":         ticker,
                "ret_21d":        ret_21d,
                "ret_5d":         ret_5d,
                "momentum_21d":   ret_21d,
                "volatility":     volatility,
                "max_drawdown":   mdd,
                "sharpe":         sharpe,
                "sortino":        sortino,
                "beta":           beta,
                "alpha":          alpha,
                "rsi_14":         rsi,
                "z_score_5d_raw": z_score_5d,
                "volume_trend":   vol_trend,
                "price_vs_ma5":   price_vs_ma5,
                "sector":         sector,
            })
        except Exception as exc:
            # Non-fatal: skip bad tickers
            records.append({"ticker": ticker, "error": str(exc)})

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Cross-sectional Z-score normalisation (feature 11)
    if "z_score_5d_raw" in df.columns:
        col = df["z_score_5d_raw"].dropna()
        if len(col) > 1:
            df["z_score_5d"] = (df["z_score_5d_raw"] - col.mean()) / col.std()
        else:
            df["z_score_5d"] = np.nan
        df.drop(columns=["z_score_5d_raw"], inplace=True)

    # 14  Global Mean Benchmark (average of normalised numeric features)
    numeric_cols = ["ret_21d", "ret_5d", "volatility", "max_drawdown",
                    "sharpe", "sortino", "beta", "alpha", "rsi_14",
                    "z_score_5d", "volume_trend", "price_vs_ma5"]
    present = [c for c in numeric_cols if c in df.columns]
    norm = df[present].apply(lambda s: (s - s.mean()) / s.std() if s.std() != 0 else s)
    df["global_mean_benchmark"] = norm.mean(axis=1)

    return df.set_index("ticker")


def get_sp500_tickers() -> list:
    """
    Fetch current S&P 500 constituent tickers from Wikipedia.
    Returns a cleaned list of ticker strings.
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    tables = pd.read_html(url)
    sp500_df = tables[0]
    tickers = sp500_df["Symbol"].str.replace(".", "-", regex=False).tolist()
    return tickers


# ── CrewAI tool wrappers ───────────────────────────────────────────────────────

@tool("Yahoo Finance Price History")
def yahoo_price_tool(ticker: str) -> str:
    """
    Retrieve the last 60 days of daily OHLCV data for a single stock ticker.
    Returns a Markdown-formatted table summary (last 10 rows).
    Input: ticker symbol string, e.g. 'AAPL'.
    """
    df = get_price_history(ticker, days=60)
    if df.empty:
        return f"No price data found for {ticker}."
    summary = df.tail(10)[["Open", "High", "Low", "Close", "Volume"]].round(2)
    return f"### {ticker} — Last 10 trading days (T-1 cutoff: {_yesterday()})\n\n{summary.to_markdown()}"


@tool("Yahoo Finance Metrics")
def yahoo_metrics_tool(tickers_csv: str) -> str:
    """
    Compute all MASFIN Table-2 quantitative metrics for a comma-separated list
    of stock tickers.  Returns a JSON string of the metrics DataFrame.
    Input: comma-separated ticker symbols, e.g. 'AAPL,MSFT,NVDA'.
    All metrics use T-1 (yesterday) as the data cutoff — no future data leakage.
    """
    tickers = [t.strip().upper() for t in tickers_csv.split(",") if t.strip()]
    if not tickers:
        return "Error: no tickers provided."
    df = get_financial_metrics(tickers)
    if df.empty:
        return "No metrics could be computed for the provided tickers."
    return df.reset_index().to_json(orient="records", indent=2)
