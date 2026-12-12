"""Generate the synthetic sample price file used by the tests and the offline
demo (data/sample_prices.csv).

These are NOT real market prices. They come from a seeded simulation with
realistic long-run returns, volatilities and correlations for eight broad
asset classes, fat-tailed (Student-t) daily shocks, and crisis regimes placed
on the real dates of the GFC, the COVID crash and the 2022 rate shock so the
stress tests have something to show. Use the app's live-data mode for real
analysis.

Run:  python scripts/make_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 102
OUT = Path(__file__).resolve().parents[1] / "data" / "sample_prices.csv"

ASSETS = ["US_EQUITY", "US_TECH", "INTL_EQUITY", "EM_EQUITY", "LONG_TREASURY", "INT_TREASURY", "GOLD", "REIT"]
ANNUAL_MU = np.array([0.09, 0.12, 0.06, 0.07, 0.035, 0.025, 0.06, 0.07])
ANNUAL_VOL = np.array([0.16, 0.22, 0.17, 0.22, 0.13, 0.05, 0.16, 0.21])
CORR = np.array(
    [
        [1.00, 0.88, 0.85, 0.75, -0.25, -0.20, 0.05, 0.75],
        [0.88, 1.00, 0.75, 0.70, -0.20, -0.15, 0.02, 0.60],
        [0.85, 0.75, 1.00, 0.82, -0.20, -0.15, 0.12, 0.68],
        [0.75, 0.70, 0.82, 1.00, -0.15, -0.10, 0.20, 0.60],
        [-0.25, -0.20, -0.20, -0.15, 1.00, 0.88, 0.25, 0.05],
        [-0.20, -0.15, -0.15, -0.10, 0.88, 1.00, 0.25, 0.05],
        [0.05, 0.02, 0.12, 0.20, 0.25, 0.25, 1.00, 0.08],
        [0.75, 0.60, 0.68, 0.60, 0.05, 0.05, 0.08, 1.00],
    ]
)
# (start, end, total move per asset over the window, vol multiplier)
CRISES = [
    ("2007-10-09", "2009-03-09", [-0.52, -0.50, -0.58, -0.60, 0.22, 0.12, 0.15, -0.68], 2.2),
    ("2020-02-19", "2020-03-23", [-0.34, -0.28, -0.33, -0.32, 0.12, 0.04, -0.03, -0.42], 3.0),
    ("2022-01-03", "2022-10-12", [-0.25, -0.33, -0.27, -0.28, -0.32, -0.11, -0.06, -0.30], 1.5),
]
DF = 5  # Student-t degrees of freedom: fat tails


def main() -> None:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2005-01-03", "2025-12-31")
    n, p = len(dates), len(ASSETS)

    daily_vol = ANNUAL_VOL / np.sqrt(252)
    daily_mu = np.log1p(ANNUAL_MU) / 252
    L = np.linalg.cholesky(CORR)

    # Student-t shocks scaled to unit variance, then correlated
    t = rng.standard_t(DF, size=(n, p)) / np.sqrt(DF / (DF - 2))
    shocks = t @ L.T

    # ANNUAL_MU is the long-run growth rate *including* crises, so calm-period
    # drift is set to make up for the crisis losses.
    drift = np.empty((n, p))
    vol_mult = np.ones((n, 1))
    in_crisis = np.zeros(n, dtype=bool)
    crisis_log_total = np.zeros(p)
    for start, end, moves, vm in CRISES:
        mask = (dates >= start) & (dates <= end)
        drift[mask] = np.log1p(np.array(moves)) / mask.sum()
        vol_mult[mask] = vm
        in_crisis |= mask
        crisis_log_total += np.log1p(np.array(moves))
    target_log_total = daily_mu * n
    drift[~in_crisis] = (target_log_total - crisis_log_total) / (~in_crisis).sum()

    log_r = drift + shocks * daily_vol * vol_mult
    prices = 100 * np.exp(np.cumsum(log_r, axis=0))
    df = pd.DataFrame(prices, index=dates, columns=ASSETS).round(4)
    df.index.name = "Date"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"Wrote {df.shape[0]} days x {df.shape[1]} assets to {OUT}")


if __name__ == "__main__":
    main()
