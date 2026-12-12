import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def sample_prices():
    from portopt import load_prices_csv

    return load_prices_csv(ROOT / "data" / "sample_prices.csv")


@pytest.fixture
def sample_returns(sample_prices):
    from portopt import to_returns

    return to_returns(sample_prices)


@pytest.fixture
def three_assets():
    """Small hand-built problem with a known structure."""
    idx = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.10, 0.04], index=idx)
    vol = np.array([0.15, 0.20, 0.05])
    corr = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.0], [0.1, 0.0, 1.0]])
    cov = pd.DataFrame(np.outer(vol, vol) * corr, index=idx, columns=idx)
    return mu, cov


@pytest.fixture
def normal_returns():
    """Long multivariate-normal daily sample, so empirical and analytic
    quantities should agree closely."""
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.3], [0.3, 2.0]]) * 1e-4
    r = rng.multivariate_normal([3e-4, 4e-4], cov, size=200_000)
    return pd.DataFrame(r, columns=["X", "Y"])
