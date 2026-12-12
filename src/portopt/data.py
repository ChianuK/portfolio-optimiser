"""Loading prices and turning them into returns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance.

    Prices are adjusted for splits and dividends, so returns computed from them
    are total returns. Tickers with no data are dropped with a warning rather
    than failing the whole request.
    """
    import yfinance as yf  # imported lazily so the library works offline

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="column"
    )
    if raw.empty:
        raise ValueError(f"No price data returned for {tickers}")

    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    if prices.shape[1] == 1 and len(tickers) == 1:
        prices.columns = tickers

    missing = [t for t in prices.columns if prices[t].dropna().empty]
    if missing:
        import warnings

        warnings.warn(f"No data for {missing}; dropping them.")
        prices = prices.drop(columns=missing)

    return clean_prices(prices)


def load_prices_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a date column first and one price column per asset."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return clean_prices(prices)


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Sort by date, drop rows where every asset is missing, and forward-fill
    short gaps (e.g. one market closed for a holiday)."""
    prices = prices.sort_index()
    prices = prices.dropna(how="all")
    prices = prices.ffill(limit=5)
    # Keep only the period where every asset has a price, so the covariance
    # matrix is estimated on a common sample.
    prices = prices.dropna(how="any")
    prices.index.name = "Date"
    return prices.astype(float)


def to_returns(prices: pd.DataFrame, kind: str = "simple") -> pd.DataFrame:
    """Daily returns from prices.

    Simple returns are used for portfolio maths because a portfolio's simple
    return is the weighted sum of its assets' simple returns. Log returns add
    up across time but not across assets.
    """
    if kind == "simple":
        rets = prices.pct_change()
    elif kind == "log":
        rets = np.log(prices / prices.shift(1))
    else:
        raise ValueError("kind must be 'simple' or 'log'")
    return rets.dropna(how="all").dropna(how="any")
