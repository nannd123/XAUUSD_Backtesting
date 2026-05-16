"""
XAU/USD Fast Backtesting Engine (Vectorized)
Optimized for speed using NumPy vectorized operations
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Optional
from datetime import datetime
import warnings
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader

import warnings
warnings.filterwarnings('ignore')


@dataclass
class BacktestConfig:
    symbol: str = "XAUUSD"
    start_date: str = "2016-01-01"
    end_date: str = "2020-12-31"
    initial_capital: float = 10000.0
    risk_per_trade: float = 1.0
    snr_min_retests: int = 2
    snr_tolerance: float = 0.001
    risk_reward_target: float = 2.0
    engulfing_min_ratio: float = 1.5


class FastBacktester:
    """
    Vectorized backtester for XAU/USD trading strategy.
    Uses NumPy for fast computation.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.results = []

    def detect_swing_highs_lows(self, highs: np.ndarray, lows: np.ndarray,
                               lookback: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """Fast vectorized swing detection"""
        n = len(highs)
        swing_highs = np.zeros(n, dtype=bool)
        swing_lows = np.zeros(n, dtype=bool)

        for i in range(lookback, n - lookback):
            window_high = highs[i-lookback:i+lookback+1]
            window_low = lows[i-lookback:i+lookback+1]

            if highs[i] == window_high.max():
                swing_highs[i] = True
            if lows[i] == window_low.min():
                swing_lows[i] = True

        return swing_highs, swing_lows

    def detect_snr_levels(self, df: pd.DataFrame, lookback: int = 100) -> dict:
        """Detect SNR levels from price data"""
        highs = df['high'].values
        lows = df['low'].values
        n = len(df)

        # Find swing points
        swing_highs, swing_lows = self.detect_swing_highs_lows(highs, lows, lookback // 4)

        snr_levels = {'support': {}, 'resistance': {}}

        # Cluster swing points into levels
        tolerance = self.config.snr_tolerance

        for idx in np.where(swing_highs)[0]:
            price = highs[idx]
            found = False
            for level_price in snr_levels['resistance']:
                if abs(level_price - price) / price < tolerance:
                    snr_levels['resistance'][level_price]['strength'] += 1
                    snr_levels['resistance'][level_price]['touches'].append(idx)
                    found = True
                    break
            if not found:
                snr_levels['resistance'][price] = {'strength': 1, 'touches': [idx]}

        for idx in np.where(swing_lows)[0]:
            price = lows[idx]
            found = False
            for level_price in snr_levels['support']:
                if abs(level_price - price) / price < tolerance:
                    snr_levels['support'][level_price]['strength'] += 1
                    snr_levels['support'][level_price]['touches'].append(idx)
                    found = True
                    break
            if not found:
                snr_levels['support'][price] = {'strength': 1, 'touches': [idx]}

        return snr_levels

    def detect_engulfing(self, opens: np.ndarray, closes: np.ndarray,
                         highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
        """Detect engulfing patterns - vectorized"""
        n = len(opens)
        signal = np.zeros(n, dtype=int)  # 1=bullish, -1=bearish, 0=none

        prev_bullish = closes[:-1] > opens[:-1]
        prev_bearish = closes[:-1] < opens[:-1]
        curr_bullish = closes[1:] > opens[1:]
        curr_bearish = closes[1:] < opens[1:]

        # Bullish engulfing
        bullish_engulfing = (prev_bearish & curr_bullish &
                           (opens[1:] <= lows[:-1]) &
                           (closes[1:] >= highs[:-1]))
        signal[1:][bullish_engulfing] = 1

        # Bearish engulfing
        bearish_engulfing = (prev_bullish & curr_bearish &
                            (opens[1:] >= highs[:-1]) &
                            (closes[1:] <= lows[:-1]))
        signal[1:][bearish_engulfing] = -1

        return signal

    def detect_structure_break(self, closes: np.ndarray, lookback: int = 20) -> np.ndarray:
        """Detect break of structure on M5"""
        n = len(closes)
        signal = np.zeros(n, dtype=int)

        recent_highs = np.array([np.max(closes[max(0,i-lookback):i]) for i in range(lookback, n)])
        recent_lows = np.array([np.min(closes[max(0,i-lookback):i]) for i in range(lookback, n)])

        threshold = 0.0005

        # BOS High
        for i in range(lookback, n):
            if closes[i] > recent_highs[i-lookback] * (1 + threshold):
                signal[i] = 1
            elif closes[i] < recent_lows[i-lookback] * (1 - threshold):
                signal[i] = -1

        return signal

    def run(self, h1_data: pd.DataFrame, m5_data: pd.DataFrame) -> pd.DataFrame:
        """Run the backtest"""
        print(f"\n{'='*60}")
        print(f"XAU/USD Fast Backtest - {self.config.symbol}")
        print(f"Period: {self.config.start_date} to {self.config.end_date}")
        print(f"{'='*60}\n")

        print("H1 candles:", len(h1_data))
        print("M5 candles:", len(m5_data))

        # Detect SNR on H1
        print("\nDetecting SNR levels on H1...")
        h1_snr = self.detect_snr_levels(h1_data)

        valid_snr = {'support': {}, 'resistance': {}}
        for direction in ['support', 'resistance']:
            for price, data in h1_snr[direction].items():
                if data['strength'] >= self.config.snr_min_retests:
                    valid_snr[direction][price] = data

        print(f"Valid SNR levels: {len(valid_snr['support'])} support, {len(valid_snr['resistance'])} resistance")

        # Detect signals on M5
        print("\nDetecting signals on M5...")

        m5_opens = m5_data['open'].values
        m5_closes = m5_data['close'].values
        m5_highs = m5_data['high'].values
        m5_lows = m5_data['low'].values
        m5_index = m5_data.index

        # Detect signals
        engulfing = self.detect_engulfing(m5_opens, m5_closes, m5_highs, m5_lows)
        bos = self.detect_structure_break(m5_closes)

        # Combine signals
        signal = np.where(engulfing != 0, engulfing, bos)

        # Find H1 SNR touches
        h1_prices = h1_data['close'].values
        h1_touches = np.zeros(len(m5_data), dtype=bool)

        snr_tolerance = self.config.snr_tolerance * 5

        for snr_price in list(valid_snr['support'].keys()) + list(valid_snr['resistance'].keys()):
            touches = np.abs(m5_closes - snr_price) / m5_closes < snr_tolerance
            h1_touches = h1_touches | touches

        # Generate trades
        print("\nGenerating trades...")
        trades = []

        in_trade = False
        trade_entry_price = 0
        trade_sl = 0
        trade_tp = 0
        trade_direction = 0

        for i in range(100, len(m5_data) - 12):
            if not in_trade:
                # Look for entry
                if signal[i] != 0 and h1_touches[i]:
                    direction = signal[i]
                    entry_price = m5_closes[i]
                    sl_price = m5_lows[i] if direction == 1 else m5_highs[i]
                    tp_distance = abs(entry_price - sl_price) * self.config.risk_reward_target
                    tp_price = entry_price + tp_distance if direction == 1 else entry_price - tp_distance

                    # Check RR ratio
                    if tp_distance / abs(entry_price - sl_price) >= self.config.risk_reward_target * 0.9:
                        in_trade = True
                        trade_entry_price = entry_price
                        trade_sl = sl_price
                        trade_tp = tp_price
                        trade_direction = direction
                        trade_entry_time = m5_index[i]
            else:
                # Check exit conditions
                price = m5_closes[i]

                if trade_direction == 1:  # Long
                    if price <= trade_sl:
                        pnl = (trade_sl - trade_entry_price) / trade_entry_price * 100
                        pnl_pts = pnl / 100 * trade_entry_price
                        trades.append({
                            'entry_time': trade_entry_time,
                            'exit_time': m5_index[i],
                            'direction': 'LONG',
                            'entry_price': trade_entry_price,
                            'exit_price': trade_sl,
                            'pnl_points': pnl_pts,
                            'pnl_percent': pnl,
                            'exit_reason': 'SL'
                        })
                        in_trade = False
                    elif price >= trade_tp:
                        pnl = (trade_tp - trade_entry_price) / trade_entry_price * 100
                        pnl_pts = pnl / 100 * trade_entry_price
                        trades.append({
                            'entry_time': trade_entry_time,
                            'exit_time': m5_index[i],
                            'direction': 'LONG',
                            'entry_price': trade_entry_price,
                            'exit_price': trade_tp,
                            'pnl_points': pnl_pts,
                            'pnl_percent': pnl,
                            'exit_reason': 'TP'
                        })
                        in_trade = False
                else:  # Short
                    if price >= trade_sl:
                        pnl = (trade_entry_price - trade_sl) / trade_entry_price * 100
                        pnl_pts = pnl / 100 * trade_entry_price
                        trades.append({
                            'entry_time': trade_entry_time,
                            'exit_time': m5_index[i],
                            'direction': 'SHORT',
                            'entry_price': trade_entry_price,
                            'exit_price': trade_sl,
                            'pnl_points': pnl_pts,
                            'pnl_percent': pnl,
                            'exit_reason': 'SL'
                        })
                        in_trade = False
                    elif price <= trade_tp:
                        pnl = (trade_entry_price - trade_tp) / trade_entry_price * 100
                        pnl_pts = pnl / 100 * trade_entry_price
                        trades.append({
                            'entry_time': trade_entry_time,
                            'exit_time': m5_index[i],
                            'direction': 'SHORT',
                            'entry_price': trade_entry_price,
                            'exit_price': trade_tp,
                            'pnl_points': pnl_pts,
                            'pnl_percent': pnl,
                            'exit_reason': 'TP'
                        })
                        in_trade = False

        df = pd.DataFrame(trades)
        return df

    def print_summary(self, results: pd.DataFrame):
        """Print backtest summary"""
        if len(results) == 0:
            print("\nNo trades generated!")
            return

        total = len(results)
        wins = len(results[results['pnl_percent'] > 0])
        losses = total - wins
        win_rate = wins / total * 100

        avg_win = results[results['pnl_percent'] > 0]['pnl_percent'].mean()
        avg_loss = results[results['pnl_percent'] <= 0]['pnl_percent'].mean()
        total_return = results['pnl_percent'].sum()

        print(f"\n{'='*60}")
        print("BACKTEST RESULTS")
        print(f"{'='*60}")
        print(f"Total Trades:     {total}")
        print(f"Wins:             {wins}")
        print(f"Losses:           {losses}")
        print(f"Win Rate:         {win_rate:.1f}%")
        print(f"Avg Win:          {avg_win:.2f}%")
        print(f"Avg Loss:         {avg_loss:.2f}%")
        print(f"Total Return:     {total_return:.1f}%")

        if avg_loss != 0:
            print(f"Profit Factor:    {abs(avg_win/avg_loss):.2f}")

        print(f"\nExit Reason Breakdown:")
        print(results['exit_reason'].value_counts().to_string())


def main():
    """Main execution with command line arguments"""
    import argparse

    parser = argparse.ArgumentParser(description='XAU/USD Fast Backtest')
    parser.add_argument('--capital', type=float, default=100000.0, help='Initial capital')
    parser.add_argument('--risk', type=float, default=1.0, help='Risk %% per trade')
    parser.add_argument('--start', type=str, default=None, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--csv', type=str, default=None, help='CSV data file path')
    parser.add_argument('--snr', type=int, default=2, help='Min SNR retests')
    parser.add_argument('--rr', type=float, default=2.0, help='Risk:Reward ratio')

    args = parser.parse_args()

    # Load data
    data_source = "UNKNOWN"
    if args.csv and os.path.exists(args.csv):
        print(f"\n>>> LOADING REAL HISTORICAL DATA <<<")
        print(f"    Source: {args.csv}")
        h1_data = DataLoader.load_csv(args.csv)
        data_source = "REAL"
    else:
        # Check for existing data
        data_path = "data/XAUUSDH1.csv"
        if os.path.exists(data_path):
            print(f"\n>>> LOADING REAL DATA <<<")
            print(f"    Source: {data_path}")
            h1_data = DataLoader.load_csv(data_path)
            data_source = "REAL"
        elif os.path.exists("data/xauusd_synthetic_H1_2016-01-01_2020-12-31.csv"):
            print(f"\n>>> WARNING: Using SYNTHETIC DATA <<<")
            h1_data = DataLoader.load_csv("data/xauusd_synthetic_H1_2016-01-01_2020-12-31.csv")
            data_source = "SYNTHETIC"
        else:
            print("Generating synthetic data...")
            from data_loader import DataLoader as DL
            h1_data = DL.generate_synthetic("2021-01-01", "2025-12-31")
            data_source = "SYNTHETIC"

    # Filter by date if specified
    if args.start:
        h1_data = h1_data[h1_data.index >= args.start]
        print(f"Filtered from: {args.start}")
    if args.end:
        h1_data = h1_data[h1_data.index <= args.end]
        print(f"Filtered to:   {args.end}")

    print(f"H1 candles: {len(h1_data):,}")
    print(f"Period: {h1_data.index.min()} to {h1_data.index.max()}")

    # Resample to M5
    m5_data = DataLoader.resample(h1_data, 'M5')
    print(f"M5 candles: {len(m5_data):,}")

    # Config
    config = BacktestConfig(
        symbol="XAUUSD",
        start_date=args.start or str(h1_data.index.min())[:10],
        end_date=args.end or str(h1_data.index.max())[:10],
        initial_capital=args.capital,
        risk_per_trade=args.risk,
        snr_min_retests=args.snr,
        risk_reward_target=args.rr
    )

    print(f"\nCapital: ${args.capital:,.2f} | Risk: {args.risk}% per trade")

    # Run backtest
    backtester = FastBacktester(config)
    results = backtester.run(h1_data, m5_data)
    backtester.print_summary(results)

    # Save
    if len(results) > 0:
        results['pnl_dollars'] = results['pnl_percent'] / 100 * args.capital
        results['data_source'] = data_source
        output_file = f'backtest_${int(args.capital)}_{int(args.risk)}pct.csv'
        results.to_csv(output_file, index=False)

        print(f"\n{'='*60}")
        print(f"DATA SOURCE: {data_source}")
        print(f"{'='*60}")
        print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()