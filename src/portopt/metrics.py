"""Portfolio statistics, both ex-ante (from mu and cov) and ex-post (from a
realised return series)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portopt.data import TRADING_DAYS


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    """Expected portfolio return: w . mu"""
    return float(np.dot(weights, mu))


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Portfolio volatility: sqrt(w' Sigma w)"""
    w = np.asarray(weights)
    return float(np.sqrt(max(w @ np.asarray(cov) @ w, 0.0)))


def sharpe_ratio(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float = 0.0) -> float:
    """Ex-ante Sharpe ratio: (w . mu - rf) / sqrt(w' Sigma w)"""
    vol = portfolio_volatility(weights, cov)
    return np.nan if vol == 0 else (portfolio_return(weights, mu) - rf) / vol


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall in cumulative value, as a negative number."""
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    return float((wealth / peak - 1).min())


def performance_summary(returns: pd.Series, rf: float = 0.0) -> dict[str, float]:
    """Realised performance of a daily return series."""
    returns = returns.dropna()
    n = len(returns)
    if n == 0:
        return {}
    total = float((1 + returns).prod())
    cagr = total ** (TRADING_DAYS / n) - 1
    vol = float(returns.std() * np.sqrt(TRADING_DAYS))
    rf_daily = (1 + rf) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    sharpe = float(excess.mean() / returns.std() * np.sqrt(TRADING_DAYS)) if vol > 0 else np.nan
    downside = returns[returns < rf_daily] - rf_daily
    downside_dev = float(np.sqrt((downside**2).sum() / n) * np.sqrt(TRADING_DAYS))
    sortino = float(excess.mean() * TRADING_DAYS / downside_dev) if downside_dev > 0 else np.nan
    mdd = max_drawdown(returns)
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max drawdown": mdd,
        "Calmar": calmar,
        "Total return": total - 1,
    }
