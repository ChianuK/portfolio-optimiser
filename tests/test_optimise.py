import numpy as np
import pandas as pd
import pytest

import portopt as po
from portopt.optimise import min_variance_closed_form


def test_weights_sum_to_one_and_respect_bounds(three_assets):
    mu, cov = three_assets
    for res in [
        po.min_variance(mu, cov, (0.0, 0.6)),
        po.max_sharpe(mu, cov, 0.02, (0.0, 0.6)),
        po.target_return(mu, cov, 0.07, (0.0, 0.6)),
    ]:
        assert res.weights.sum() == pytest.approx(1.0, abs=1e-8)
        assert (res.weights >= -1e-8).all() and (res.weights <= 0.6 + 1e-8).all()


def test_min_variance_matches_closed_form_when_unconstrained(three_assets):
    mu, cov = three_assets
    numeric = po.min_variance(mu, cov, bounds=(-5, 5)).weights
    exact = min_variance_closed_form(cov)
    np.testing.assert_allclose(numeric.values, exact.values, atol=1e-6)


def test_two_asset_min_variance_formula():
    s1, s2, rho = 0.2, 0.1, 0.3
    s12 = rho * s1 * s2
    cov = pd.DataFrame([[s1**2, s12], [s12, s2**2]], index=["a", "b"], columns=["a", "b"])
    mu = pd.Series([0.1, 0.05], index=["a", "b"])
    w_a = (s2**2 - s12) / (s1**2 + s2**2 - 2 * s12)
    assert po.min_variance(mu, cov).weights["a"] == pytest.approx(w_a, abs=1e-6)


def test_max_sharpe_matches_tangency_formula_when_unconstrained(three_assets):
    mu, cov = three_assets
    rf = 0.02
    x = np.linalg.solve(cov.values, mu.values - rf)
    exact = x / x.sum()
    numeric = po.max_sharpe(mu, cov, rf, bounds=(-5, 5)).weights.values
    np.testing.assert_allclose(numeric, exact, atol=1e-5)


def test_max_sharpe_beats_every_frontier_and_random_portfolio(sample_returns):
    mu, cov = po.estimate(sample_returns)
    rf = 0.02
    best = po.max_sharpe(mu, cov, rf).sharpe
    frontier = po.efficient_frontier(mu, cov, 30, rf=rf)
    cloud = po.random_portfolios(mu, cov, 3000, rf)
    assert best >= frontier.sharpe.max() - 1e-6
    assert best >= cloud.sharpe.max() - 1e-9


def test_frontier_is_monotonic_and_dominates_random_portfolios(sample_returns):
    mu, cov = po.estimate(sample_returns)
    f = po.efficient_frontier(mu, cov, 30)
    assert (np.diff(f["return"]) > -1e-9).all()
    assert (np.diff(f["volatility"]) > -1e-7).all()
    cloud = po.random_portfolios(mu, cov, 3000)
    # No random portfolio should have lower vol than the frontier at the same return
    frontier_vol = np.interp(cloud["return"], f["return"], f["volatility"])
    inside = (cloud["return"] >= f["return"].min()) & (cloud["return"] <= f["return"].max())
    assert (cloud.volatility[inside] >= frontier_vol[inside] - 1e-4).all()


def test_target_return_hits_target(three_assets):
    mu, cov = three_assets
    res = po.target_return(mu, cov, 0.075)
    assert res.expected_return == pytest.approx(0.075, abs=1e-7)


def test_unreachable_target_raises(three_assets):
    mu, cov = three_assets
    with pytest.raises(ValueError):
        po.target_return(mu, cov, 0.20)


def test_infeasible_bounds_raise(three_assets):
    mu, cov = three_assets
    with pytest.raises(ValueError):
        po.min_variance(mu, cov, bounds=(0.0, 0.2))  # 3 x 20% < 100%


def test_risk_parity_equalises_risk_contributions(sample_returns):
    mu, cov = po.estimate(sample_returns)
    rp = po.risk_parity(mu, cov)
    rc = po.risk_contributions(rp.weights, cov)
    np.testing.assert_allclose(rc.values, 1 / len(rc), atol=1e-5)
    assert rc.sum() == pytest.approx(1.0)


def test_risk_contributions_sum_to_one(three_assets):
    mu, cov = three_assets
    w = pd.Series([0.2, 0.3, 0.5], index=mu.index)
    assert po.risk_contributions(w, cov).sum() == pytest.approx(1.0)


def test_max_sharpe_falls_back_when_nothing_beats_rf(three_assets):
    mu, cov = three_assets
    with pytest.warns(UserWarning):
        res = po.max_sharpe(mu - 0.2, cov, rf=0.0)
    mv = po.min_variance(mu - 0.2, cov)
    np.testing.assert_allclose(res.weights.values, mv.weights.values, atol=1e-8)
