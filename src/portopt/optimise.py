"""Mean-variance optimisation, risk parity and the efficient frontier.

All inputs are annualised: mu is a Series of expected returns and cov a
DataFrame covariance matrix, both indexed by asset. Weights always sum to 1.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from portopt.metrics import portfolio_return, portfolio_volatility, sharpe_ratio

Bounds = tuple[float, float]


@dataclass
class OptimisationResult:
    name: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float

    def as_dict(self) -> dict:
        return {
            "Portfolio": self.name,
            "Expected return": self.expected_return,
            "Volatility": self.volatility,
            "Sharpe": self.sharpe,
        }


def _result(name: str, w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float) -> OptimisationResult:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)  # tidy solver dust
    w = w / w.sum()
    return OptimisationResult(
        name=name,
        weights=pd.Series(w, index=mu.index),
        expected_return=portfolio_return(w, mu.values),
        volatility=portfolio_volatility(w, cov.values),
        sharpe=sharpe_ratio(w, mu.values, cov.values, rf),
    )


def _check_bounds(n: int, bounds: Bounds) -> list[Bounds]:
    lo, hi = bounds
    if lo * n > 1 + 1e-12 or hi * n < 1 - 1e-12:
        raise ValueError(
            f"Weight bounds {bounds} make it impossible for {n} weights to sum to 1."
        )
    return [bounds] * n


def _solve(objective, n: int, bounds: Bounds, constraints: list, x0=None, jac=None) -> np.ndarray:
    budget = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}
    x0 = np.full(n, 1.0 / n) if x0 is None else x0
    res = minimize(
        objective,
        x0,
        jac=jac,
        method="SLSQP",
        bounds=_check_bounds(n, bounds),
        constraints=[budget, *constraints],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        warnings.warn(f"Optimiser did not fully converge: {res.message}")
    return res.x


def equal_weight(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> OptimisationResult:
    """1/N benchmark. Hard to beat out of sample because it estimates nothing."""
    n = len(mu)
    return _result("Equal weight", np.full(n, 1.0 / n), mu, cov, rf)


def min_variance(
    mu: pd.Series, cov: pd.DataFrame, bounds: Bounds = (0.0, 1.0), rf: float = 0.0
) -> OptimisationResult:
    """Lowest-volatility portfolio. Ignores expected returns entirely, which
    makes it more robust than max-Sharpe because means are the hardest
    thing to estimate."""
    S = cov.values
    w = _solve(lambda w: w @ S @ w, len(mu), bounds, [], jac=lambda w: 2 * S @ w)
    return _result("Minimum variance", w, mu, cov, rf)


def max_sharpe(
    mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, bounds: Bounds = (0.0, 1.0)
) -> OptimisationResult:
    """Tangency portfolio: highest (return - rf) / volatility."""
    m, S = mu.values, cov.values
    if np.all(m <= rf):
        # Every Sharpe ratio is negative, and "maximising" it would favour the
        # most volatile asset (dividing a negative number by a bigger vol).
        # The sensible defensive choice is the lowest-risk portfolio.
        warnings.warn("No asset beats the risk-free rate; falling back to minimum variance.")
        res = min_variance(mu, cov, bounds, rf)
        res.name = "Maximum Sharpe"
        return res

    def neg_sharpe(w):
        vol = np.sqrt(w @ S @ w)
        return -(w @ m - rf) / vol

    def grad(w):
        var = w @ S @ w
        vol = np.sqrt(var)
        ex = w @ m - rf
        return -(m * vol - ex * (S @ w) / vol) / var

    # Start from the best of a few candidates; the problem is non-convex in w
    # once bounds bind, so a sensible start avoids poor local optima.
    starts = [np.full(len(m), 1 / len(m)), min_variance(mu, cov, bounds).weights.values]
    best = min((_solve(neg_sharpe, len(m), bounds, [], x0=x0, jac=grad) for x0 in starts), key=neg_sharpe)
    return _result("Maximum Sharpe", best, mu, cov, rf)


def target_return(
    mu: pd.Series,
    cov: pd.DataFrame,
    target: float,
    bounds: Bounds = (0.0, 1.0),
    rf: float = 0.0,
    x0: np.ndarray | None = None,
) -> OptimisationResult:
    """Lowest-volatility portfolio that earns a given expected return."""
    m, S = mu.values, cov.values
    lo, hi = _return_range(m, bounds)
    if not lo - 1e-9 <= target <= hi + 1e-9:
        raise ValueError(f"Target {target:.2%} outside achievable range [{lo:.2%}, {hi:.2%}]")
    ret_con = {"type": "eq", "fun": lambda w: w @ m - target, "jac": lambda w: m}
    w = _solve(lambda w: w @ S @ w, len(m), bounds, [ret_con], x0=x0, jac=lambda w: 2 * S @ w)
    return _result(f"Target {target:.1%}", w, mu, cov, rf)


def _return_range(m: np.ndarray, bounds: Bounds) -> tuple[float, float]:
    """Smallest and largest expected return any valid portfolio can reach,
    found with two small linear programmes."""
    n = len(m)
    kw = dict(A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[bounds] * n, method="highs")
    lo = linprog(m, **kw).fun
    hi = -linprog(-m, **kw).fun
    return lo, hi


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 50,
    bounds: Bounds = (0.0, 1.0),
    rf: float = 0.0,
) -> pd.DataFrame:
    """Trace the efficient frontier from the minimum-variance portfolio up to
    the highest achievable return.

    Returns one row per point with columns: return, volatility, sharpe, and
    one weight column per asset.
    """
    mv = min_variance(mu, cov, bounds, rf)
    _, hi = _return_range(mu.values, bounds)
    targets = np.linspace(mv.expected_return, hi, n_points)

    rows, x0 = [], mv.weights.values
    for t in targets:
        r = target_return(mu, cov, t, bounds, rf, x0=x0)
        x0 = r.weights.values  # warm start the next point
        rows.append({"return": r.expected_return, "volatility": r.volatility, "sharpe": r.sharpe, **r.weights.to_dict()})
    return pd.DataFrame(rows)


def risk_contributions(weights: pd.Series | np.ndarray, cov: pd.DataFrame) -> pd.Series:
    """Share of total portfolio volatility coming from each asset.

    RC_i = w_i * (Sigma w)_i / sigma_p, and the RC_i add up to sigma_p.
    Returned as fractions that sum to 1.
    """
    w = np.asarray(weights, dtype=float)
    S = cov.values
    vol = np.sqrt(w @ S @ w)
    rc = w * (S @ w) / vol
    return pd.Series(rc / vol, index=cov.index)


def risk_parity(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> OptimisationResult:
    """Equal risk contribution portfolio (long-only).

    Solved via the convex formulation of Maillard, Roncalli and Teiletche
    (2010): minimise 0.5 w'Sw - (1/n) sum(log w_i) over w > 0, then rescale
    so the weights sum to 1. At the optimum every asset contributes the same
    amount of risk.
    """
    S = cov.values
    n = len(mu)
    b = np.full(n, 1.0 / n)

    def f(y):
        return 0.5 * y @ S @ y - b @ np.log(y)

    def g(y):
        return S @ y - b / y

    y0 = 1.0 / np.sqrt(np.diag(S))  # inverse-vol start is already close
    res = minimize(f, y0, jac=g, method="L-BFGS-B", bounds=[(1e-12, None)] * n, options={"ftol": 1e-15, "gtol": 1e-12})
    return _result("Risk parity", res.x / res.x.sum(), mu, cov, rf)


def min_variance_closed_form(cov: pd.DataFrame) -> pd.Series:
    """Unconstrained (shorting allowed) minimum-variance weights:
    w = Sigma^-1 1 / (1' Sigma^-1 1). Used to check the numerical optimiser."""
    ones = np.ones(len(cov))
    x = np.linalg.solve(cov.values, ones)
    return pd.Series(x / x.sum(), index=cov.index)
