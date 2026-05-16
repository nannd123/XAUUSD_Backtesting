"""
XAU/USD Backtesting Runner
Simple script to run the backtest with configurable parameters.
"""

import sys
import os
from pathlib import Path

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest_engine import (
    BacktestConfig,
    MultiTimeframeBacktester,
    DataDownloader
)
import pandas as pd


def find_existing_data():
    """Find existing CSV data files in data folder"""
    data_dir = Path("data")
    if not data_dir.exists():
        return None

    csv_files = list(data_dir.glob("*.csv"))
    if csv_files:
        # Return the most recent H1 data file
        h1_files = [f for f in csv_files if "H1" in f.name or "h1" in f.name or "xauusd" in f.name.lower()]
        if h1_files:
            return str(sorted(h1_files, key=os.path.getmtime)[-1])
        return str(csv_files[0])
    return None


def run_backtest(
    symbol: str = "XAUUSD",
    start_date: str = "2021-01-01",
    end_date: str = "2026-01-01",
    initial_capital: float = 10000.0,
    risk_per_trade: float = 1.0,
    snr_min_retests: int = 2,
    rr_target: float = 2.0,
    csv_path: str = None
):
    """
    Run the backtest with custom parameters.

    Parameters:
    -----------
    symbol : str
        Trading symbol (default: XAUUSD)
    start_date : str
        Backtest start date (YYYY-MM-DD)
    end_date : str
        Backtest end date (YYYY-MM-DD)
    initial_capital : float
        Starting capital in USD
    risk_per_trade : float
        Risk per trade in percentage
    snr_min_retests : int
        Minimum retests for valid SNR (default: 2)
    rr_target : float
        Target Risk:Reward ratio (default: 2.0)
    csv_path : str
        Path to CSV file (optional - will auto-detect if not provided)
    """
    print(f"\n{'='*60}")
    print(f"XAU/USD BACKTEST - {symbol}")
    print(f"Period: {start_date} to {end_date}")
    print(f"{'='*60}\n")

    # Configuration
    config = BacktestConfig(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        risk_per_trade=risk_per_trade,
        snr_min_retests=snr_min_retests,
        risk_reward_target=rr_target
    )

    # Check for existing data
    if csv_path is None:
        csv_path = find_existing_data()

    # Load data
    if csv_path and os.path.exists(csv_path):
        print(f"Loading REAL data from: {csv_path}")
        h1_data = DataDownloader.load_csv(csv_path, "H1")
        print(">>> USING REAL HISTORICAL DATA <<<")
    else:
        print("WARNING: No existing data found!")
        print("Generating synthetic data (for testing only)...")
        print(">>> FOR REAL BACKTEST: Please add CSV file to data/ folder <<<")
        h1_data = DataDownloader.generate_synthetic_data(
            start_date=start_date,
            end_date=end_date,
            timeframe_minutes=60,
            initial_price=1800.0
        )

    print(f"H1 candles: {len(h1_data):,}")

    # Create M5 data
    m5_data = DataDownloader.resample_to_m5(h1_data)
    print(f"M5 candles: {len(m5_data):,}")

    # Run backtest
    backtester = MultiTimeframeBacktester(config)
    results = backtester.run(h1_data, m5_data)

    if len(results) > 0:
        # Save results
        output_file = f"results_{symbol}_{start_date}_{end_date}.csv"
        results.to_csv(output_file, index=False)
        print(f"\nResults saved to: {output_file}")

        # Generate equity curve
        _plot_equity_curve(results, symbol)

    return results


def _plot_equity_curve(results: pd.DataFrame, symbol: str):
    """Plot equity curve and drawdown"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        fig, axes = plt.subplots(3, 1, figsize=(14, 10))

        # Equity Curve
        cumulative_pnl = (1 + results['pnl_percent'] / 100).cumprod()
        axes[0].plot(cumulative_pnl.values, color='blue', linewidth=1.5)
        axes[0].set_title(f'{symbol} - Equity Curve', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Cumulative Return')
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(y=1, color='black', linestyle='--', alpha=0.5)

        # Drawdown
        running_max = cumulative_pnl.expanding().max()
        drawdown = (cumulative_pnl - running_max) / running_max * 100
        axes[1].fill_between(range(len(drawdown)), drawdown.values, 0,
                           color='red', alpha=0.5)
        axes[1].set_title('Drawdown', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Drawdown (%)')
        axes[1].grid(True, alpha=0.3)

        # Trade Distribution
        colors = ['green' if x > 0 else 'red' for x in results['pnl_percent']]
        axes[2].bar(range(len(results)), results['pnl_percent'], color=colors, alpha=0.7)
        axes[2].set_title('Trade P&L Distribution', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Trade Number')
        axes[2].set_ylabel('P&L (%)')
        axes[2].grid(True, alpha=0.3, axis='y')
        axes[2].axhline(y=0, color='black', linestyle='-', alpha=0.5)

        plt.tight_layout()
        plt.savefig(f'equity_curve_{symbol}.png', dpi=150, bbox_inches='tight')
        print(f"Equity curve saved to: equity_curve_{symbol}.png")
        plt.close()

    except ImportError:
        print("matplotlib not installed. Skipping chart generation.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='XAU/USD Backtest')
    parser.add_argument('--capital', type=float, default=100000.0, help='Initial capital (default: $100,000)')
    parser.add_argument('--risk', type=float, default=1.0, help='Risk per trade %% (default: 1.0)')
    parser.add_argument('--start', type=str, default='2021-01-01', help='Start date YYYY-MM-DD')
    parser.add_argument('--end', type=str, default='2026-01-01', help='End date YYYY-MM-DD')
    parser.add_argument('--csv', type=str, default=None, help='Path to CSV data file')
    parser.add_argument('--snr', type=int, default=2, help='Min SNR retests (default: 2)')
    parser.add_argument('--rr', type=float, default=2.0, help='Risk:Reward target (default: 2.0)')

    args = parser.parse_args()

    results = run_backtest(
        symbol="XAUUSD",
        start_date=args.start,
        end_date=args.end,
        initial_capital=args.capital,
        snr_min_retests=args.snr,
        rr_target=args.rr,
        csv_path=args.csv
    )

    print("\n" + "="*60)
    print("BACKTEST COMPLETE")
    print("="*60)