import numpy as np
import pandas as pd
import pytest

import portopt as po
from portopt.estimators import ledoit_wolf_shrinkage


def test_ledoit_wolf_matches_scikit_learn(sample_returns):
    sk = pytest.importorskip("sklearn.covariance")
    X = sample_returns.iloc[:300].values
    ours, delta = ledoit_wolf_shrinkage(X)
    ref = sk.LedoitWolf().fit(X)
    assert delta == pytest.approx(ref.shrinkage_, rel=1e-8)
    np.testing.assert_allclose(ours, ref.covariance_, rtol=1e-8)


def test_shrinkage_is_bigger_with_fewer_observations(sample_returns):
    _, d_small = ledoit_wolf_shrinkage(sample_returns.iloc[:40].values)
    _, d_large = ledoit_wolf_shrinkage(sample_returns.values)
    assert 0 <= d_large < d_small <= 1


def test_annualisation(sample_returns):
    mu = po.mean_returns(sample_returns)
    cov = po.sample_covariance(sample_returns)
    assert mu.iloc[0] == pytest.approx(sample_returns.iloc[:, 0].mean() * 252)
    assert cov.iloc[0, 0] == pytest.approx(sample_returns.iloc[:, 0].var() * 252)


def test_max_drawdown_known_series():
    # 100 -> 120 -> 90 -> 130: worst fall is 120 -> 90 = -25%
    r = pd.Series([0.2, 90 / 120 - 1, 130 / 90 - 1])
    assert po.max_drawdown(r) == pytest.approx(-0.25)


def test_cagr_known_series():
    # Doubling over exactly 252 days is a 100% CAGR
    r = pd.Series(np.full(252, 2 ** (1 / 252) - 1))
    assert po.performance_summary(r)["CAGR"] == pytest.approx(1.0)


def test_portfolio_vol_formula():
    cov = np.array([[0.04, 0.006], [0.006, 0.01]])
    w = np.array([0.5, 0.5])
    expected = np.sqrt(0.25 * 0.04 + 0.25 * 0.01 + 2 * 0.25 * 0.006)
    assert po.portfolio_volatility(w, cov) == pytest.approx(expected)


def test_simple_vs_log_returns():
    px = pd.DataFrame({"a": [100.0, 110.0, 99.0]}, index=pd.date_range("2024-01-01", periods=3))
    simple = po.to_returns(px)
    log = po.to_returns(px, "log")
    np.testing.assert_allclose(simple["a"], [0.1, -0.1])
    np.testing.assert_allclose(log["a"], np.log([1.1, 0.9]))
