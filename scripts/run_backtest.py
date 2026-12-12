"""Print the out-of-sample backtest table from the command line.

Examples:
    python scripts/run_backtest.py --sample
    python scripts/run_backtest.py --tickers SPY QQQ EFA EEM TLT IEF GLD VNQ --start 2007-01-01
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import portopt as po  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+")
    ap.add_argument("--start", default="2007-01-01")
    ap.add_argument("--sample", action="store_true", help="use the bundled synthetic data")
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--rebalance", type=int, default=21)
    ap.add_argument("--cost-bps", type=float, default=10)
    ap.add_argument("--rf", type=float, default=0.0)
    args = ap.parse_args()

    if args.sample or not args.tickers:
        prices = po.load_prices_csv(ROOT / "data" / "sample_prices.csv")
        print("Using synthetic sample data.\n")
    else:
        prices = po.load_prices(args.tickers, start=args.start)

    rets = po.to_returns(prices)
    bt = po.walk_forward_backtest(rets, args.lookback, args.rebalance, args.cost_bps, rf=args.rf)
    print(f"{rets.index[args.lookback]:%Y-%m-%d} to {rets.index[-1]:%Y-%m-%d}, "
          f"lookback {args.lookback}d, rebalance every {args.rebalance}d, costs {args.cost_bps:g} bps\n")
    cols = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Avg turnover"]
    print(bt.summary[cols].to_string(float_format=lambda x: f"{x:8.3f}"))


if __name__ == "__main__":
    main()
