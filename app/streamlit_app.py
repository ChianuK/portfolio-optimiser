"""Interactive front end for portopt.

Run from the repo root:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import portopt as po  # noqa: E402

SAMPLE_PATH = ROOT / "data" / "sample_prices.csv"
DEFAULT_TICKERS = "SPY, QQQ, EFA, EEM, TLT, IEF, GLD, VNQ"

# Categorical slots, assigned in fixed order to the four strategies
COLORS = {
    "Equal weight": "#257de0",
    "Minimum variance": "#f47230",
    "Maximum Sharpe": "#00b894",
    "Risk parity": "#6a4ce2",
}
GRID = "#e6e6e6"
MUTED = "#666666"
SEQ_BLUE = [[0, "#d6e6f9"], [1, "#0b3d7a"]]
DIVERGING = [[0, "#c63b3c"], [0.5, "#f2f2f2"], [1, "#1f6bc2"]]

st.set_page_config(page_title="Portfolio Optimiser", layout="wide")


def style(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=13, color="#191919"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="white"),
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


NA = "–"


def pct(x, dp=1):
    return NA if pd.isna(x) else f"{x:.{dp}%}"


def fmt_table(df: pd.DataFrame, formats) -> pd.DataFrame:
    """Format numbers as display strings. Streamlit shows missing values as
    'None' even with a Styler na_rep, so we format ourselves."""
    out = df.copy().astype(object)
    for col in df.columns:
        f = formats.get(col, pct) if isinstance(formats, dict) else formats
        out[col] = [NA if pd.isna(v) else (f(v) if callable(f) else f.format(v)) for v in df[col]]
    return out


# ---------------------------------------------------------------- data

@st.cache_data(show_spinner="Downloading prices...", ttl=3600)
def get_live(tickers: tuple[str, ...], start: str) -> pd.DataFrame:
    return po.load_prices(list(tickers), start=start)


@st.cache_data
def get_sample() -> pd.DataFrame:
    return po.load_prices_csv(SAMPLE_PATH)


with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Live (Yahoo Finance)", "Sample data (synthetic)", "Upload CSV"])
    prices = None
    try:
        if source.startswith("Live"):
            tickers = st.text_input("Tickers", DEFAULT_TICKERS)
            start = st.date_input("Start date", date(2010, 1, 1), min_value=date(1995, 1, 1))
            tick = tuple(t.strip().upper() for t in tickers.split(",") if t.strip())
            if len(tick) < 2:
                st.warning("Enter at least two tickers.")
            else:
                prices = get_live(tick, str(start))
        elif source.startswith("Sample"):
            prices = get_sample()
            st.caption("Simulated prices for eight asset classes. Not real market data.")
        else:
            up = st.file_uploader("CSV: Date column, then one price column per asset", type="csv")
            if up is not None:
                prices = po.load_prices_csv(up)
    except Exception as e:  # network errors, bad tickers, malformed CSV
        st.error(f"Could not load prices: {e}")

    st.header("Assumptions")
    rf = st.number_input("Risk-free rate (annual)", 0.0, 0.10, 0.03, 0.0025, format="%.4f")
    max_w = st.slider("Max weight per asset", 0.10, 1.0, 1.0, 0.05)
    cov_method = st.selectbox("Covariance estimator", ["ledoit_wolf", "sample"], format_func=lambda s: {"ledoit_wolf": "Ledoit-Wolf shrinkage", "sample": "Sample covariance"}[s])
    mean_method = st.selectbox("Expected returns", ["historical", "ewma"], format_func=str.capitalize)

st.title("Portfolio Optimisation & Risk")

if prices is None or prices.shape[1] < 2:
    st.info("Choose a data source in the sidebar to begin.")
    st.stop()

returns = po.to_returns(prices)
n_assets = returns.shape[1]
if max_w * n_assets < 1:
    st.error(f"With {n_assets} assets the max weight must be at least {1 / n_assets:.0%}.")
    st.stop()
bounds = (0.0, max_w)

st.caption(
    f"{n_assets} assets · {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y} · "
    f"{len(returns):,} trading days"
    + (" · synthetic sample data" if source.startswith("Sample") else "")
)


@st.cache_data(show_spinner="Optimising...")
def run_optimisation(returns: pd.DataFrame, rf, bounds, cov_method, mean_method):
    mu, cov = po.estimate(returns, mean_method=mean_method, cov_method=cov_method)
    ports = {
        "Equal weight": po.equal_weight(mu, cov, rf),
        "Minimum variance": po.min_variance(mu, cov, bounds, rf),
        "Maximum Sharpe": po.max_sharpe(mu, cov, rf, bounds),
        "Risk parity": po.risk_parity(mu, cov, rf),
    }
    frontier = po.efficient_frontier(mu, cov, 60, bounds, rf)
    cloud = po.random_portfolios(mu, cov, 4000, rf)
    return mu, cov, ports, frontier, cloud


mu, cov, ports, frontier, cloud = run_optimisation(returns, rf, bounds, cov_method, mean_method)

tabs = st.tabs(["Efficient frontier", "Allocation", "Risk", "Monte Carlo", "Stress tests", "Backtest", "Method"])

# ---------------------------------------------------------------- frontier
with tabs[0]:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cloud.volatility, y=cloud["return"], mode="markers", name="Random portfolios",
        marker=dict(size=4, color=cloud.sharpe, colorscale=SEQ_BLUE, opacity=0.5,
                    colorbar=dict(title="Sharpe", thickness=10, len=0.6)),
        hovertemplate="Vol %{x:.1%}<br>Return %{y:.1%}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=frontier.volatility, y=frontier["return"], mode="lines", name="Efficient frontier",
        line=dict(color="#191919", width=2),
        hovertemplate="Vol %{x:.1%}<br>Return %{y:.1%}<extra>Frontier</extra>",
    ))
    tan = ports["Maximum Sharpe"]
    if tan.sharpe > 0:
        x_end = frontier.volatility.max() * 1.05
        fig.add_trace(go.Scatter(
            x=[0, x_end], y=[rf, rf + tan.sharpe * x_end], mode="lines", name="Capital market line",
            line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip",
        ))
    for name, p in ports.items():
        fig.add_trace(go.Scatter(
            x=[p.volatility], y=[p.expected_return], mode="markers+text", name=name,
            text=[name], textposition="middle right", textfont=dict(color="#191919", size=12),
            marker=dict(size=12, color=COLORS[name], line=dict(color="white", width=2)),
            hovertemplate=f"<b>{name}</b><br>Vol %{{x:.1%}}<br>Return %{{y:.1%}}<br>Sharpe {p.sharpe:.2f}<extra></extra>",
        ))
    style(fig, 520, xaxis_title="Annualised volatility", yaxis_title="Expected annual return")
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    summary = pd.DataFrame([p.as_dict() for p in ports.values()]).set_index("Portfolio")
    st.dataframe(summary.style.format({"Expected return": pct, "Volatility": pct, "Sharpe": "{:.2f}"}), use_container_width=True)
    st.caption("Expected returns are historical estimates and carry large error. Treat the frontier as a map of trade-offs, not a forecast.")

# ---------------------------------------------------------------- allocation
with tabs[1]:
    choice = st.radio("Portfolio", list(ports), horizontal=True, key="alloc")
    p = ports[choice]
    rc = po.risk_contributions(p.weights, cov)
    df = pd.DataFrame({"Weight": p.weights, "Risk contribution": rc}).sort_values("Weight")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Capital vs risk**")
        fig = go.Figure()
        fig.add_bar(y=df.index, x=df["Weight"], orientation="h", name="Capital weight", marker_color=COLORS[choice],
                    hovertemplate="%{y}: %{x:.1%}<extra>Weight</extra>")
        fig.add_bar(y=df.index, x=df["Risk contribution"], orientation="h", name="Share of risk", marker_color="#b9b9b9",
                    hovertemplate="%{y}: %{x:.1%}<extra>Risk share</extra>")
        style(fig, 60 + 45 * n_assets, barmode="group", bargap=0.25, bargroupgap=0.1)
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Capital weight is where the money goes; share of risk is where the volatility comes from.")
    with c2:
        st.markdown("**Correlation of daily returns**")
        corr = returns.corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale=DIVERGING,
            text=corr.round(2).values, texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>", colorbar=dict(thickness=10),
        ))
        style(fig, 60 + 45 * n_assets)
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    table = pd.DataFrame({
        "Weight": p.weights, "Risk contribution": rc,
        "Exp. return": mu, "Volatility": np.sqrt(np.diag(cov)),
    }).sort_values("Weight", ascending=False)
    st.dataframe(table.style.format(pct), use_container_width=True)
    st.download_button("Download weights (CSV)", table.to_csv().encode(), f"{choice.lower().replace(' ', '_')}_weights.csv")

# ---------------------------------------------------------------- risk
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    choice = c1.selectbox("Portfolio", list(ports), index=2, key="risk")
    alpha = c2.select_slider("Confidence", [0.90, 0.95, 0.975, 0.99], value=0.95, format_func=lambda a: f"{a:.1%}")
    horizon = c3.select_slider("Horizon (trading days)", [1, 5, 10, 21], value=1)
    w = ports[choice].weights
    report = po.risk_report(returns, w, alpha, horizon)
    value = st.number_input("Portfolio value ($)", 1_000, 1_000_000_000, 1_000_000, 10_000)

    shown = report.copy()
    shown["VaR ($)"] = shown["VaR"] * value
    shown["CVaR ($)"] = shown["CVaR"] * value
    st.dataframe(fmt_table(shown, {"VaR": pct, "CVaR": pct, "VaR ($)": "${:,.0f}", "CVaR ($)": "${:,.0f}"}), use_container_width=True)
    st.caption(
        f"VaR: the loss over {horizon} day(s) that is exceeded only {1 - alpha:.1%} of the time. "
        "CVaR (expected shortfall): the average loss when that threshold is breached. "
        "If historical VaR sits above parametric VaR, returns have fatter tails than a normal distribution."
    )

    st.markdown("**Distribution of daily portfolio returns**")
    port_r = returns @ w
    h_var = report.loc["Historical", "VaR"] if horizon == 1 else po.historical_var(returns, w, alpha, 1)[0]
    p_var = po.parametric_var(returns, w, alpha, 1)[0]
    fig = go.Figure(go.Histogram(x=port_r, nbinsx=120, marker_color="#257de0", marker_line=dict(color="white", width=1),
                                 hovertemplate="Return %{x:.2%}<br>Days %{y}<extra></extra>", name="Daily returns"))
    for v, lab, dash, y in [(h_var, "Historical VaR", "solid", 1.0), (p_var, "Normal VaR", "dash", 0.9)]:
        fig.add_vline(x=-v, line=dict(color="#191919", width=1.5, dash=dash))
        fig.add_annotation(x=-v, y=y, yref="paper", text=f"{lab} (1-day) {v:.2%}  ", showarrow=False, xanchor="right", font=dict(size=11, color=MUTED))
    style(fig, 380, showlegend=False)
    fig.update_xaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- monte carlo
with tabs[3]:
    c1, c2, c3, c4 = st.columns(4)
    choice = c1.selectbox("Portfolio", list(ports), index=2, key="mc")
    years = c2.slider("Horizon (years)", 1, 10, 3)
    n_paths = c3.select_slider("Paths", [1_000, 5_000, 10_000, 20_000], value=5_000)
    method = c4.radio("Model", ["normal", "bootstrap"], format_func={"normal": "Normal", "bootstrap": "Bootstrap"}.get, horizontal=True)
    start_val = st.number_input("Starting value ($)", 1_000, 1_000_000_000, 100_000, 10_000, key="mcv")

    st.markdown(f"**{n_paths:,} simulated paths**")
    paths = po.simulate_portfolio_paths(ports[choice].weights.values, returns, 252 * years, n_paths, method, start_val, seed=7)
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    t = np.arange(paths.shape[1]) / 252

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=q[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=q[0], fill="tonexty", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="5th-95th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=q[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=q[1], fill="tonexty", fillcolor="rgba(37,125,224,0.35)", line=dict(width=0), name="25th-75th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=q[2], line=dict(color="#257de0", width=2), name="Median",
                             customdata=np.stack([q[0], q[4]], axis=1),
                             hovertemplate="Year %{x:.1f}<br>Median $%{y:,.0f}<br>5th $%{customdata[0]:,.0f}<br>95th $%{customdata[1]:,.0f}<extra></extra>"))
    style(fig, 440, xaxis_title="Years", hovermode="x")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(fig, use_container_width=True)

    end = paths[:, -1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Median ending value", f"${np.median(end):,.0f}")
    m2.metric("Chance of a loss", pct((end < start_val).mean()))
    m3.metric("5th percentile", f"${np.percentile(end, 5):,.0f}")
    m4.metric("Worst path drawdown (median)", pct(np.median((paths / np.maximum.accumulate(paths, axis=1) - 1).min(axis=1))))
    st.caption("Normal: correlated Gaussian daily returns. Bootstrap: real historical days resampled, which keeps fat tails. Both assume daily rebalancing and independent days.")

# ---------------------------------------------------------------- stress
with tabs[4]:
    st.subheader("Historical crises")
    rows = {}
    for name, p in ports.items():
        rows[name] = po.historical_stress_test(p.weights, prices)["Portfolio return"]
    stress = pd.DataFrame(rows)
    covered = stress.dropna(how="all")
    if covered.empty:
        st.info("The price history doesn't cover any of the crisis windows. Try an earlier start date.")
    else:
        fig = go.Figure()
        for name in ports:
            fig.add_bar(y=covered.index, x=covered[name], name=name, orientation="h", marker_color=COLORS[name],
                        hovertemplate="%{y}<br>" + name + ": %{x:.1%}<extra></extra>")
        style(fig, 120 + 90 * len(covered), barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fmt_table(stress, pct), use_container_width=True)
    st.caption("Buy-and-hold return from the market peak to trough in each window. Blank rows fall outside your data.")

    st.subheader("Hypothetical shock")
    choice = st.selectbox("Portfolio", list(ports), index=2, key="shock")
    cols = st.columns(min(n_assets, 4))
    shocks = {a: cols[i % len(cols)].number_input(f"{a} move (%)", -100.0, 100.0, -10.0, 1.0, key=f"s_{a}") / 100
              for i, a in enumerate(returns.columns)}
    st.metric("Instant portfolio return", pct(po.shock_scenario(ports[choice].weights, shocks)))

# ---------------------------------------------------------------- backtest
with tabs[5]:
    st.write("Each strategy is re-estimated using only the trailing window of data at every rebalance, so these are out-of-sample results.")
    c1, c2, c3 = st.columns(3)
    lookback = c1.select_slider("Lookback (days)", [63, 126, 252, 504], value=252)
    every = c2.select_slider("Rebalance every (days)", [5, 21, 63], value=21)
    cost = c3.slider("Transaction cost (bps)", 0, 50, 10)

    if len(returns) <= lookback + 60:
        st.warning("Not enough history for this lookback. Pick a shorter one or an earlier start date.")
    else:
        @st.cache_data(show_spinner="Backtesting...")
        def run_bt(returns, lookback, every, cost, cov_method, rf, bounds):
            strategies = po.backtest.default_strategies(rf, bounds)
            return po.walk_forward_backtest(returns, lookback, every, cost, strategies, cov_method, rf)

        bt = run_bt(returns, lookback, every, cost, cov_method, rf, bounds)
        st.markdown("**Growth of $1 (net of costs, log scale)**")
        fig = go.Figure()
        for name in bt.wealth:
            fig.add_scatter(x=bt.wealth.index, y=bt.wealth[name], name=name, line=dict(color=COLORS[name], width=2),
                            hovertemplate="%{x|%d %b %Y}<br>" + name + ": %{y:.2f}<extra></extra>")
        style(fig, 440, hovermode="x unified")
        fig.update_yaxes(type="log")
        st.plotly_chart(fig, use_container_width=True)

        fmt = {c: pct for c in ["CAGR", "Volatility", "Max drawdown", "Total return", "Avg turnover"]}
        fmt.update({c: "{:.2f}" for c in ["Sharpe", "Sortino", "Calmar"]})
        st.dataframe(fmt_table(bt.summary, fmt), use_container_width=True)
        st.caption("Avg turnover is the one-way fraction of the portfolio traded per rebalance. "
                   "Max-Sharpe usually trades far more because small changes in estimated means swing its weights.")

# ---------------------------------------------------------------- method
with tabs[6]:
    st.markdown((ROOT / "docs" / "methodology.md").read_text() if (ROOT / "docs" / "methodology.md").exists() else "See docs/methodology.md")
