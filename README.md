# Portfolio Optimiser

[![tests](https://github.com/ChianuK/portfolio-optimiser/actions/workflows/tests.yml/badge.svg)](https://github.com/ChianuK/portfolio-optimiser/actions/workflows/tests.yml)

A Python library and interactive Streamlit app for building portfolios, measuring their risk, and testing whether the optimisation actually works out of sample.

![Efficient frontier](docs/images/frontier.png)

## What it does

- **Optimisation:** minimum variance, maximum Sharpe, target return, risk parity and equal weight, with per-asset weight limits. The efficient frontier and capital market line are plotted against 4,000 random portfolios.
- **Estimation:** historical or EWMA expected returns, and sample or **Ledoit-Wolf shrinkage** covariance (implemented from the paper and tested against scikit-learn).
- **Risk:** Value at Risk and Expected Shortfall by five methods: historical, parametric, Cornish-Fisher, Monte Carlo normal and Monte Carlo bootstrap. It also shows risk contributions per asset and a correlation heatmap.
- **Monte Carlo:** multi-year projections of portfolio value from correlated-normal or bootstrapped returns, with percentile bands, probability of loss and drawdown statistics.
- **Stress testing:** replays the GFC, the 2011 euro crisis, Q4 2018, the COVID crash and the 2022 rate shock, and applies custom per-asset shocks.
- **Walk-forward backtest:** every strategy is re-estimated at each rebalance using only past data, with drifting weights and transaction costs on turnover. A test proves there is no look-ahead.

## The main finding

In-sample, maximum Sharpe wins by construction. Out of sample it often doesn't. Its weights depend on estimated expected returns, which are extremely noisy, so they swing from one rebalance to the next. The backtest shows max-Sharpe trading roughly **10x more than the other strategies**, with no better risk-adjusted return than equal weight or risk parity:

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Avg turnover |
|---|---|---|---|---|---|
| Equal weight | 10.5% | 13.3% | 0.82 | -42.8% | 2.1% |
| Minimum variance | 3.7% | 5.3% | 0.71 | -19.1% | 2.5% |
| Maximum Sharpe | 9.1% | 14.0% | 0.69 | -50.9% | 22.4% |
| Risk parity | 7.0% | 8.8% | 0.82 | -29.9% | 2.4% |

*Bundled synthetic dataset, Dec 2005–Dec 2025, 1-year lookback, monthly rebalance, 10 bps costs, r_f = 0. Run `python scripts/run_backtest.py --tickers SPY QQQ EFA EEM TLT IEF GLD VNQ` for real ETF data.*

This matches the wider literature (DeMiguel, Garlappi & Uppal, 2009) and is why shrinkage estimators, weight limits and risk-based portfolios exist.

![Backtest](docs/images/backtest.png)

## Quick start

```bash
git clone https://github.com/ChianuK/portfolio-optimiser.git
cd portfolio-optimiser
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"

streamlit run app/streamlit_app.py   # the app
pytest                                # 33 tests
python scripts/run_backtest.py --sample
```

In the app's sidebar, choose **Live** to pull prices from Yahoo Finance for any tickers, **Sample data** to run offline, or **Upload CSV** (date column, then one price column per asset).

### Using the library

```python
import portopt as po

prices = po.load_prices(["SPY", "TLT", "GLD", "EFA"], start="2010-01-01")
returns = po.to_returns(prices)
mu, cov = po.estimate(returns, cov_method="ledoit_wolf")

tangency = po.max_sharpe(mu, cov, rf=0.03, bounds=(0, 0.4))
print(tangency.weights, tangency.sharpe)

print(po.risk_report(returns, tangency.weights, alpha=0.99, horizon=10))
bt = po.walk_forward_backtest(returns, lookback=252, rebalance_every=21, cost_bps=10)
print(bt.summary)
```

## Project structure

```
src/portopt/
  data.py         price loading (Yahoo Finance / CSV), cleaning, returns
  estimators.py   expected returns, sample and Ledoit-Wolf covariance
  optimise.py     min variance, max Sharpe, target return, risk parity, frontier
  metrics.py      ex-ante and realised performance statistics
  risk.py         VaR / ES: historical, parametric, Cornish-Fisher, Monte Carlo
  simulate.py     Monte Carlo paths (Cholesky normal, bootstrap), random portfolios
  stress.py       historical crisis replay and hypothetical shocks
  backtest.py     walk-forward out-of-sample backtest with costs
app/streamlit_app.py
tests/            analytic and property-based checks
scripts/          sample-data generator, CLI backtest
docs/methodology.md
```

## How it's tested

The tests check the numerical code against answers known to be right, not just that it runs:

- The minimum-variance optimiser matches the closed form Σ⁻¹1 / 1ᵀΣ⁻¹1 when unconstrained, plus the two-asset textbook formula.
- Maximum Sharpe matches the tangency formula Σ⁻¹(μ − r_f), normalised, and beats every frontier point and random portfolio.
- The efficient frontier is monotonic, and no random portfolio lies to the left of it.
- Risk parity gives every asset exactly 1/n of the risk.
- Ledoit-Wolf shrinkage intensity and covariance match scikit-learn to 1e-8.
- On a large normal sample, historical, Monte Carlo and Cornish-Fisher VaR all converge to the analytic value.
- The backtest's equal-weight returns match a hand-written drift-and-rebalance loop exactly.
- **No look-ahead:** scrambling all data after a rebalance date leaves that date's weights unchanged.

CI runs the suite on Python 3.10 and 3.12 on every push.

## Design decisions

- **Simple returns, not log returns.** Portfolio returns are linear in weights only for simple returns.
- **SLSQP with analytic gradients.** Accurate and fast for problems this size, and it handles bounds and equality constraints directly. Max Sharpe is solved from two starting points because it is not convex once weight limits bind.
- **Risk parity via the log-barrier formulation.** It is convex, so it has a unique solution, unlike a direct least-squares fit of risk contributions.
- **Frontier range found by linear programming.** This gives the exact highest achievable return under the weight limits, so the frontier never asks the optimiser for an impossible target.
- **Max Sharpe falls back to minimum variance** when no asset beats the risk-free rate. Otherwise "maximising" a negative Sharpe ratio would favour the most volatile asset.

See [docs/methodology.md](docs/methodology.md) for the maths and limitations.

## About the sample data

`data/sample_prices.csv` is **synthetic**. It is generated by `scripts/make_sample_data.py` from a seeded model with realistic returns, volatilities and correlations for eight asset classes, fat-tailed shocks, and crisis regimes placed on real crisis dates. It exists so the tests and demo run offline. Use live data for real conclusions.

## Licence

MIT
