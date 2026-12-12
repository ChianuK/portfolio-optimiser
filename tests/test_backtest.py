import numpy as np
import pandas as pd
import pytest

import portopt as po
from portopt.backtest import default_strategies


@pytest.fixture
def short_returns(sample_returns):
    return sample_returns.iloc[:800]


def test_no_look_ahead(short_returns):
    """Weights chosen at a rebalance date must not change if we scramble
    everything from that date onwards."""
    lookback, every = 252, 21
    base = po.walk_forward_backtest(short_returns, lookback, every)

    k = 5
    t = lookback + k * every
    tampered = short_returns.copy()
    rng = np.random.default_rng(0)
    tampered.iloc[t:] = rng.normal(0, 0.05, size=tampered.iloc[t:].shape)
    alt = po.walk_forward_backtest(tampered, lookback, every)

    for name in base.weights:
        pd.testing.assert_frame_equal(base.weights[name].iloc[: k + 1], alt.weights[name].iloc[: k + 1])
        # Returns before day t are untouched too
        np.testing.assert_allclose(base.returns[name].iloc[: k * every], alt.returns[name].iloc[: k * every])


def test_equal_weight_matches_manual_calculation(short_returns):
    """With zero costs, the backtest's equal-weight returns must match a
    hand-rolled drift-and-rebalance loop."""
    lookback, every = 252, 21
    bt = po.walk_forward_backtest(
        short_returns, lookback, every, cost_bps=0,
        strategies={"EW": default_strategies()["Equal weight"]},
    )
    R = short_returns.values
    n = R.shape[1]
    expected = []
    for d in range(lookback, len(R)):
        if (d - lookback) % every == 0:
            w = np.full(n, 1 / n)
        r = w @ R[d]
        expected.append(r)
        w = w * (1 + R[d]) / (1 + r)
    np.testing.assert_allclose(bt.returns["EW"].values, expected, atol=1e-14)


def test_costs_reduce_returns(short_returns):
    free = po.walk_forward_backtest(short_returns, cost_bps=0)
    costly = po.walk_forward_backtest(short_returns, cost_bps=50)
    for name in free.returns:
        assert costly.wealth[name].iloc[-1] < free.wealth[name].iloc[-1]


def test_summary_has_every_strategy(short_returns):
    bt = po.walk_forward_backtest(short_returns)
    assert set(bt.summary.index) == set(default_strategies())
    assert {"CAGR", "Sharpe", "Max drawdown", "Avg turnover"} <= set(bt.summary.columns)


def test_too_little_data_raises(short_returns):
    with pytest.raises(ValueError):
        po.walk_forward_backtest(short_returns.iloc[:100], lookback=252)
