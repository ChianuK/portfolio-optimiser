import numpy as np
import pandas as pd
import pytest
from scipy import stats

import portopt as po

W = np.array([0.6, 0.4])


def test_parametric_var_formula(normal_returns):
    port = normal_returns @ W
    z = stats.norm.ppf(0.99)
    expected = -port.mean() + z * port.std()
    var, cvar = po.parametric_var(normal_returns, W, 0.99)
    assert var == pytest.approx(expected)
    assert cvar > var


def test_methods_agree_on_normal_data(normal_returns):
    p_var, p_cvar = po.parametric_var(normal_returns, W, 0.95)
    h_var, h_cvar = po.historical_var(normal_returns, W, 0.95)
    mc_var, mc_cvar = po.monte_carlo_var(normal_returns, W, 0.95, n_paths=200_000, seed=1)
    cf = po.cornish_fisher_var(normal_returns, W, 0.95)
    for v in (h_var, mc_var, cf):
        assert v == pytest.approx(p_var, rel=0.02)
    for c in (h_cvar, mc_cvar):
        assert c == pytest.approx(p_cvar, rel=0.03)


def test_cvar_at_least_var(sample_returns):
    w = np.full(sample_returns.shape[1], 1 / sample_returns.shape[1])
    report = po.risk_report(sample_returns, w, 0.99, horizon=5)
    ok = report.dropna()
    assert (ok["CVaR"] >= ok["VaR"]).all()


def test_fat_tails_raise_historical_var_above_normal(sample_returns):
    # Sample data uses Student-t shocks, so at 99% the empirical tail is fatter
    w = np.full(sample_returns.shape[1], 1 / sample_returns.shape[1])
    h, _ = po.historical_var(sample_returns, w, 0.99)
    p, _ = po.parametric_var(sample_returns, w, 0.99)
    assert h > p


def test_simulation_shape_and_reproducibility(sample_returns):
    w = np.full(sample_returns.shape[1], 1 / sample_returns.shape[1])
    a = po.simulate_portfolio_paths(w, sample_returns, 20, 500, seed=3, initial_value=100)
    b = po.simulate_portfolio_paths(w, sample_returns, 20, 500, seed=3, initial_value=100)
    assert a.shape == (500, 21)
    assert (a[:, 0] == 100).all()
    np.testing.assert_array_equal(a, b)


def test_bootstrap_only_uses_historical_days(sample_returns):
    w = np.full(sample_returns.shape[1], 1 / sample_returns.shape[1])
    paths = po.simulate_portfolio_paths(w, sample_returns, 1, 2000, method="bootstrap", seed=0)
    drawn = np.round(paths[:, 1] - 1, 12)
    hist = set(np.round((sample_returns.values @ w), 12))
    assert set(drawn) <= hist


def test_normal_simulation_moments(normal_returns):
    paths = po.simulate_portfolio_paths(W, normal_returns, 1, 100_000, seed=5)
    r = paths[:, 1] - 1
    port = normal_returns @ W
    assert r.mean() == pytest.approx(port.mean(), abs=3e-5)
    assert r.std() == pytest.approx(port.std(), rel=0.01)


def test_shock_scenario():
    w = pd.Series({"a": 0.5, "b": 0.3, "c": 0.2})
    assert po.shock_scenario(w, {"a": -0.2, "b": 0.1}) == pytest.approx(-0.07)


def test_stress_test_buy_and_hold():
    idx = pd.bdate_range("2020-02-19", "2020-03-23")
    prices = pd.DataFrame({"a": np.linspace(100, 50, len(idx)), "b": np.full(len(idx), 100.0)}, index=idx)
    w = pd.Series({"a": 0.5, "b": 0.5})
    out = po.historical_stress_test(w, prices)
    assert out.loc["COVID crash", "Portfolio return"] == pytest.approx(-0.25)
    assert np.isnan(out.loc["Global Financial Crisis", "Portfolio return"])
