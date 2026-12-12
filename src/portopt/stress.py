"""Stress testing: replay historical crises and apply hypothetical shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Peak-to-trough windows for the US equity market (S&P 500) in each episode.
STRESS_PERIODS: dict[str, tuple[str, str]] = {
    "Dot-com crash": ("2000-03-24", "2002-10-09"),
    "Global Financial Crisis": ("2007-10-09", "2009-03-09"),
    "2011 euro crisis / US downgrade": ("2011-04-29", "2011-10-03"),
    "Q4 2018 sell-off": ("2018-09-20", "2018-12-24"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-01-03", "2022-10-12"),
}


def historical_stress_test(
    weights: pd.Series, prices: pd.DataFrame, periods: dict[str, tuple[str, str]] | None = None
) -> pd.DataFrame:
    """How the portfolio would have done in each crisis window.

    Assumes buy-and-hold: the weights are set at the start of the window and
    then drift with prices. Windows not covered by the price history are
    reported as missing rather than silently skipped.
    """
    periods = periods or STRESS_PERIODS
    px = prices[weights.index]
    rows = []
    for name, (start, end) in periods.items():
        window = px.loc[start:end]
        covered = (
            not window.empty
            and window.index[0] <= pd.Timestamp(start) + pd.Timedelta(days=7)
            and window.index[-1] >= pd.Timestamp(end) - pd.Timedelta(days=7)
        )
        if not covered:
            rows.append({"Scenario": name, "Start": start, "End": end, "Portfolio return": np.nan, "Max drawdown": np.nan, "Worst asset": None})
            continue
        rel = window / window.iloc[0]
        value = rel @ weights
        dd = float((value / value.cummax() - 1).min())
        asset_ret = rel.iloc[-1] - 1
        rows.append(
            {
                "Scenario": name,
                "Start": start,
                "End": end,
                "Portfolio return": float(value.iloc[-1] - 1),
                "Max drawdown": dd,
                "Worst asset": f"{asset_ret.idxmin()} ({asset_ret.min():.1%})",
            }
        )
    return pd.DataFrame(rows).set_index("Scenario")


def shock_scenario(weights: pd.Series, shocks: dict[str, float]) -> float:
    """Instant portfolio return if each asset moves by the given fraction.
    Assets not listed are assumed unchanged."""
    s = pd.Series(shocks).reindex(weights.index).fillna(0.0)
    return float(weights @ s)
