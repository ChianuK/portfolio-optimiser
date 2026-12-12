## Methodology

### Returns
Prices are dividend- and split-adjusted, so daily returns are total returns. Portfolio maths uses **simple** returns, because a portfolio's simple return is the weighted sum of its assets' returns: r_p = w · r. Annual figures scale daily means by 252 and daily variances by 252.

### Estimating μ and Σ
- **Expected returns:** historical mean, or an exponentially weighted mean (span 126 days) that favours recent data. Means are by far the noisiest input. With 16% annual volatility, ten years of data still leaves a standard error of about 5% on the mean.
- **Covariance:** the sample covariance, or **Ledoit-Wolf shrinkage** towards a scaled identity matrix, Σ̂ = δF + (1 − δ)S. The intensity δ is chosen analytically to minimise expected squared error, so it grows when there is little data relative to the number of assets. Shrinkage stops the optimiser from exploiting estimation noise in tiny eigenvalues.

### Portfolios
All portfolios are fully invested (Σw = 1) with per-asset bounds (long-only by default).

| Portfolio | Problem | Notes |
|---|---|---|
| Minimum variance | min wᵀΣw | Ignores μ, so it is the most robust to estimation error |
| Maximum Sharpe | max (wᵀμ − r_f) / √(wᵀΣw) | Solved with SLSQP and an analytic gradient, from two starting points. Falls back to minimum variance if no asset beats r_f |
| Target return | min wᵀΣw s.t. wᵀμ = target | Used to trace the frontier |
| Risk parity | each asset contributes 1/n of total risk | Convex reformulation (Maillard, Roncalli & Teiletche, 2010): min ½yᵀΣy − (1/n)Σlog yᵢ, then w = y / Σy |
| Equal weight | wᵢ = 1/n | Benchmark. It estimates nothing, so it has no estimation error |

**Efficient frontier:** the achievable return range under the bounds is found with two linear programmes. The frontier is then traced from the minimum-variance return to the maximum, warm-starting each solve from the previous point.

**Risk contributions:** RCᵢ = wᵢ(Σw)ᵢ / σ_p. These sum to σ_p (Euler's theorem, since volatility is homogeneous of degree 1 in w).

### Value at Risk and Expected Shortfall
Reported as positive loss fractions at confidence α over h days.
- **Historical:** the empirical α-quantile of losses (overlapping h-day compounded returns when h > 1).
- **Parametric:** VaR = −μ_h + z_α σ_h, ES = −μ_h + σ_h φ(z_α)/(1 − α).
- **Cornish-Fisher:** adjusts the normal quantile for sample skewness and excess kurtosis.
- **Monte Carlo:** 20,000 simulated outcomes from a correlated normal model, or bootstrapped historical days.

### Monte Carlo projection
- **Normal model:** daily asset returns r ~ N(μ, Σ), generated as μ + Lz with Σ = LLᵀ (Cholesky), so correlations are preserved.
- **Bootstrap model:** whole historical days are resampled with replacement, which keeps fat tails and the cross-asset structure of real days.

Both models assume daily rebalancing to fixed weights and independent days (no volatility clustering).

### Stress tests
Buy-and-hold portfolio return over the US equity peak-to-trough window of each historical crisis, plus a user-defined instantaneous shock to each asset.

### Walk-forward backtest
At every rebalance date t, only returns from [t − lookback, t) are used to estimate μ and Σ and choose weights. Weights then drift with prices until the next rebalance. Transaction costs are charged on one-way turnover, ½Σ|w_target − w_drifted|. A test in the suite scrambles all data after t and checks that the weights chosen at t do not change, which proves there is no look-ahead.

### Limitations
- Mean-variance optimisation is only as good as its inputs. Small changes in μ cause large swings in max-Sharpe weights, which is why it usually trades the most and often loses to simpler portfolios out of sample.
- Variance treats upside and downside the same, and correlations rise in crises, so diversification fails when it is needed most.
- Risk is measured from one historical sample. VaR says nothing about losses beyond the threshold, which is why ES is shown alongside it.
- No taxes, borrowing costs or liquidity constraints are modelled.
