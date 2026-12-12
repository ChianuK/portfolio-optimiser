"""portopt: portfolio optimisation and risk analytics."""

from portopt.data import load_prices, load_prices_csv, to_returns, TRADING_DAYS
from portopt.estimators import (
    mean_returns,
    sample_covariance,
    ledoit_wolf_covariance,
    estimate,
)
from portopt.metrics import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    performance_summary,
    max_drawdown,
)
from portopt.optimise import (
    OptimisationResult,
    min_variance,
    max_sharpe,
    target_return,
    risk_parity,
    equal_weight,
    efficient_frontier,
    risk_contributions,
)
from portopt.risk import (
    historical_var,
    parametric_var,
    cornish_fisher_var,
    monte_carlo_var,
    risk_report,
)
from portopt.simulate import simulate_portfolio_paths, random_portfolios
from portopt.stress import STRESS_PERIODS, historical_stress_test, shock_scenario
from portopt.backtest import walk_forward_backtest, BacktestResult

__version__ = "0.1.0"

__all__ = [
    "TRADING_DAYS",
    "load_prices",
    "load_prices_csv",
    "to_returns",
    "mean_returns",
    "sample_covariance",
    "ledoit_wolf_covariance",
    "estimate",
    "portfolio_return",
    "portfolio_volatility",
    "sharpe_ratio",
    "performance_summary",
    "max_drawdown",
    "OptimisationResult",
    "min_variance",
    "max_sharpe",
    "target_return",
    "risk_parity",
    "equal_weight",
    "efficient_frontier",
    "risk_contributions",
    "historical_var",
    "parametric_var",
    "cornish_fisher_var",
    "monte_carlo_var",
    "risk_report",
    "simulate_portfolio_paths",
    "random_portfolios",
    "STRESS_PERIODS",
    "historical_stress_test",
    "shock_scenario",
    "walk_forward_backtest",
    "BacktestResult",
]
