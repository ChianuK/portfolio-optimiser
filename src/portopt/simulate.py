"""Monte Carlo simulation of portfolio values and random portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_portfolio_paths(
    weights: np.ndarray,
    daily_returns: pd.DataFrame,
    horizon_days: int = 252,
    n_paths: int = 10_000,
    method: str = "normal",
    initial_value: float = 1.0,
    seed: int | None = None,
    chunk: int = 2_000,
) -> np.ndarray:
    """Simulate portfolio value paths.

    method="normal": draw daily asset returns from a multivariate normal with
        the historical mean vector and covariance (via Cholesky), so
        correlations between assets are preserved.
    method="bootstrap": resample whole historical days with replacement.
        Keeps fat tails and the cross-asset structure of real days, but
        assumes days are independent.

    The portfolio is rebalanced to `weights` daily, so its daily return is
    simply w . r_t.

    Returns an array of shape (n_paths, horizon_days + 1) starting at
    initial_value.
    """
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=float)
    R = daily_returns.values
    out = np.empty((n_paths, horizon_days + 1))
    out[:, 0] = initial_value

    if method == "normal":
        mu = R.mean(axis=0)
        L = np.linalg.cholesky(np.cov(R, rowvar=False) + 1e-14 * np.eye(R.shape[1]))
        # Portfolio return is linear in r, so w.r ~ N(w.mu, w'Sw). Drawing the
        # full asset vector keeps the code honest and lets us reuse it.
        for start in range(0, n_paths, chunk):
            m = min(chunk, n_paths - start)
            z = rng.standard_normal((m, horizon_days, R.shape[1]))
            asset_r = mu + z @ L.T
            port_r = asset_r @ w
            out[start : start + m, 1:] = initial_value * np.cumprod(1 + port_r, axis=1)
    elif method == "bootstrap":
        port_hist = R @ w
        idx = rng.integers(0, len(port_hist), size=(n_paths, horizon_days))
        out[:, 1:] = initial_value * np.cumprod(1 + port_hist[idx], axis=1)
    else:
        raise ValueError("method must be 'normal' or 'bootstrap'")
    return out


def random_portfolios(
    mu: pd.Series, cov: pd.DataFrame, n: int = 5_000, rf: float = 0.0, seed: int | None = 0
) -> pd.DataFrame:
    """Random long-only portfolios (uniform over the simplex via a Dirichlet
    draw). Useful for showing that the frontier really is the edge of the
    feasible set."""
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu)), size=n)
    rets = W @ mu.values
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, cov.values, W))
    return pd.DataFrame({"return": rets, "volatility": vols, "sharpe": (rets - rf) / vols})
