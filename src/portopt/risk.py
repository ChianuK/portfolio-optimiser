"""Value at Risk and Expected Shortfall (CVaR).

Convention: VaR and CVaR are reported as positive loss fractions. A 1-day 95%
VaR of 0.021 means "on 95% of days we expect to lose less than 2.1%". CVaR is
the average loss on the days that are worse than VaR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from portopt.simulate import simulate_portfolio_paths


def _portfolio_series(returns: pd.DataFrame, weights) -> pd.Series:
    w = pd.Series(weights, index=returns.columns) if not isinstance(weights, pd.Series) else weights
    return returns[w.index] @ w


def _horizon_returns(port: pd.Series, horizon: int) -> np.ndarray:
    """Overlapping compounded returns over `horizon` days."""
    if horizon == 1:
        return port.values
    growth = np.log1p(port).rolling(horizon).sum().dropna()
    return np.expm1(growth.values)


def historical_var(returns: pd.DataFrame, weights, alpha: float = 0.95, horizon: int = 1) -> tuple[float, float]:
    """Historical simulation: read VaR straight off the empirical loss
    distribution. No distributional assumption, but only knows about the
    past it has seen."""
    r = _horizon_returns(_portfolio_series(returns, weights), horizon)
    losses = -r
    var = float(np.quantile(losses, alpha))
    cvar = float(losses[losses >= var].mean())
    return var, cvar


def parametric_var(returns: pd.DataFrame, weights, alpha: float = 0.95, horizon: int = 1) -> tuple[float, float]:
    """Variance-covariance (normal) VaR. Fast and smooth, but understates tail
    risk when returns have fat tails, which daily equity returns do."""
    port = _portfolio_series(returns, weights)
    mu, sigma = port.mean() * horizon, port.std() * np.sqrt(horizon)
    z = stats.norm.ppf(alpha)
    var = -mu + z * sigma
    cvar = -mu + sigma * stats.norm.pdf(z) / (1 - alpha)
    return float(var), float(cvar)


def cornish_fisher_var(returns: pd.DataFrame, weights, alpha: float = 0.95, horizon: int = 1) -> float:
    """Normal VaR with the quantile adjusted for skewness and excess kurtosis
    (Cornish-Fisher expansion). A cheap fix for fat tails."""
    port = _portfolio_series(returns, weights)
    mu, sigma = port.mean() * horizon, port.std() * np.sqrt(horizon)
    s = stats.skew(port)
    k = stats.kurtosis(port)  # excess kurtosis
    z = stats.norm.ppf(1 - alpha)  # left-tail quantile (negative)
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return float(-(mu + z_cf * sigma))


def monte_carlo_var(
    returns: pd.DataFrame,
    weights,
    alpha: float = 0.95,
    horizon: int = 1,
    n_paths: int = 20_000,
    method: str = "normal",
    seed: int | None = 42,
) -> tuple[float, float]:
    """Simulate many horizon outcomes and read VaR off the simulated losses."""
    w = pd.Series(weights, index=returns.columns) if not isinstance(weights, pd.Series) else weights
    paths = simulate_portfolio_paths(
        w.values,
        returns[w.index],
        horizon_days=horizon,
        n_paths=n_paths,
        method=method,
        seed=seed,
    )
    losses = -(paths[:, -1] - 1.0)
    var = float(np.quantile(losses, alpha))
    cvar = float(losses[losses >= var].mean())
    return var, cvar


def risk_report(returns: pd.DataFrame, weights, alpha: float = 0.95, horizon: int = 1) -> pd.DataFrame:
    """VaR and CVaR from every method side by side."""
    h_var, h_cvar = historical_var(returns, weights, alpha, horizon)
    p_var, p_cvar = parametric_var(returns, weights, alpha, horizon)
    cf_var = cornish_fisher_var(returns, weights, alpha, horizon)
    mc_var, mc_cvar = monte_carlo_var(returns, weights, alpha, horizon, method="normal")
    bs_var, bs_cvar = monte_carlo_var(returns, weights, alpha, horizon, method="bootstrap")
    return pd.DataFrame(
        {
            "VaR": [h_var, p_var, cf_var, mc_var, bs_var],
            "CVaR": [h_cvar, p_cvar, np.nan, mc_cvar, bs_cvar],
        },
        index=["Historical", "Parametric (normal)", "Cornish-Fisher", "Monte Carlo (normal)", "Monte Carlo (bootstrap)"],
    )
