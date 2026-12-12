"""Walk-forward (out-of-sample) backtest of allocation strategies.

At each rebalance date the strategy only sees the trailing `lookback` days of
returns, estimates mu and cov from them, picks weights, and then holds those
weights (letting them drift with prices) until the next rebalance. This is the
honest way to judge an optimiser: in-sample, max-Sharpe always wins by
construction; out of sample, estimation error often hands the win to simpler
portfolios.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from portopt.estimators import estimate
from portopt.metrics import performance_summary
from portopt import optimise

Strategy = Callable[[pd.Series, pd.DataFrame], np.ndarray]


def default_strategies(rf: float = 0.0, bounds=(0.0, 1.0)) -> dict[str, Strategy]:
    return {
        "Equal weight": lambda mu, cov: optimise.equal_weight(mu, cov).weights.values,
        "Minimum variance": lambda mu, cov: optimise.min_variance(mu, cov, bounds).weights.values,
        "Maximum Sharpe": lambda mu, cov: optimise.max_sharpe(mu, cov, rf, bounds).weights.values,
        "Risk parity": lambda mu, cov: optimise.risk_parity(mu, cov).weights.values,
    }


@dataclass
class BacktestResult:
    returns: pd.DataFrame  # daily net returns, one column per strategy
    weights: dict[str, pd.DataFrame]  # target weights at each rebalance
    turnover: pd.DataFrame  # one-way turnover at each rebalance
    rf: float = 0.0
    summary: pd.DataFrame = field(init=False)

    def __post_init__(self):
        rows = {name: performance_summary(self.returns[name], self.rf) for name in self.returns}
        self.summary = pd.DataFrame(rows).T
        self.summary["Avg turnover"] = self.turnover.mean()

    @property
    def wealth(self) -> pd.DataFrame:
        return (1 + self.returns).cumprod()


def walk_forward_backtest(
    returns: pd.DataFrame,
    lookback: int = 252,
    rebalance_every: int = 21,
    cost_bps: float = 10.0,
    strategies: dict[str, Strategy] | None = None,
    cov_method: str = "ledoit_wolf",
    rf: float = 0.0,
) -> BacktestResult:
    """Run every strategy over the same out-of-sample period.

    cost_bps is charged on one-way turnover at each rebalance (10 bps = 0.10%
    of the value traded), and deducted from that day's return.
    """
    if len(returns) <= lookback + 1:
        raise ValueError(f"Need more than {lookback + 1} days of returns; got {len(returns)}.")
    strategies = strategies or default_strategies(rf)
    R = returns.values
    dates = returns.index
    n_days, n_assets = R.shape
    rebal_idx = list(range(lookback, n_days, rebalance_every))

    out_rets = {name: np.zeros(n_days - lookback) for name in strategies}
    out_w = {name: [] for name in strategies}
    out_to = {name: [] for name in strategies}

    for name, strat in strategies.items():
        w_cur = np.zeros(n_assets)  # start in cash, so the first trade pays costs
        for k, t in enumerate(rebal_idx):
            window = returns.iloc[t - lookback : t]  # strictly before day t: no look-ahead
            mu, cov = estimate(window, cov_method=cov_method)
            with warnings.catch_warnings():
                # Short windows often produce "all means below rf" etc.; the
                # strategies already handle these cases.
                warnings.simplefilter("ignore")
                w_tgt = np.asarray(strat(mu, cov), dtype=float)
            turnover = 0.5 * np.abs(w_tgt - w_cur).sum() if w_cur.any() else 1.0
            out_w[name].append(w_tgt)
            out_to[name].append(turnover)

            end = rebal_idx[k + 1] if k + 1 < len(rebal_idx) else n_days
            w = w_tgt.copy()
            for d in range(t, end):
                r_p = w @ R[d]
                if d == t:
                    r_p -= turnover * cost_bps / 1e4
                out_rets[name][d - lookback] = r_p
                # weights drift with relative performance
                w = w * (1 + R[d]) / (1 + w @ R[d])
            w_cur = w

    rebal_dates = dates[rebal_idx]
    return BacktestResult(
        returns=pd.DataFrame(out_rets, index=dates[lookback:]),
        weights={n: pd.DataFrame(v, index=rebal_dates, columns=returns.columns) for n, v in out_w.items()},
        turnover=pd.DataFrame(out_to, index=rebal_dates),
        rf=rf,
    )
