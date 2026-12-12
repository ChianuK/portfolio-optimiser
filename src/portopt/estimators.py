"""Estimating expected returns and the covariance matrix.

Everything here takes daily returns and returns annualised figures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portopt.data import TRADING_DAYS


def mean_returns(
    returns: pd.DataFrame, method: str = "historical", span: int = 126
) -> pd.Series:
    """Annualised expected returns.

    historical: arithmetic mean of daily returns x 252.
    ewma: exponentially weighted mean, so recent data counts for more.
    """
    if method == "historical":
        mu = returns.mean()
    elif method == "ewma":
        mu = returns.ewm(span=span).mean().iloc[-1]
    else:
        raise ValueError("method must be 'historical' or 'ewma'")
    return mu * TRADING_DAYS


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised sample covariance (unbiased, n - 1 denominator)."""
    return returns.cov() * TRADING_DAYS


def ledoit_wolf_shrinkage(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards a scaled
    identity matrix.

    The sample covariance is noisy when the number of observations is not much
    bigger than the number of assets, and optimisers latch on to that noise.
    Shrinkage pulls extreme estimates back towards an average, with the amount
    chosen to minimise expected squared error.

    Returns (shrunk covariance, shrinkage intensity in [0, 1]). The covariance
    uses the 1/n (maximum likelihood) normalisation, matching the paper.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    X = X - X.mean(axis=0)

    S = X.T @ X / n
    mu = np.trace(S) / p
    target = mu * np.eye(p)

    # d2: how far the sample covariance is from the target
    d2 = np.sum((S - target) ** 2) / p
    # b2: estimated sampling error of S
    X2 = X**2
    b2_bar = (np.sum(X2.T @ X2) / n - np.sum(S**2)) / (n * p)
    b2 = min(b2_bar, d2)

    shrinkage = 0.0 if d2 == 0 else b2 / d2
    shrunk = shrinkage * target + (1 - shrinkage) * S
    return shrunk, float(shrinkage)


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised Ledoit-Wolf covariance as a DataFrame."""
    shrunk, _ = ledoit_wolf_shrinkage(returns.values)
    return pd.DataFrame(shrunk * TRADING_DAYS, index=returns.columns, columns=returns.columns)


def estimate(
    returns: pd.DataFrame, mean_method: str = "historical", cov_method: str = "ledoit_wolf"
) -> tuple[pd.Series, pd.DataFrame]:
    """Convenience wrapper: (annualised mean, annualised covariance)."""
    mu = mean_returns(returns, method=mean_method)
    if cov_method == "ledoit_wolf":
        cov = ledoit_wolf_covariance(returns)
    elif cov_method == "sample":
        cov = sample_covariance(returns)
    else:
        raise ValueError("cov_method must be 'ledoit_wolf' or 'sample'")
    return mu, cov
