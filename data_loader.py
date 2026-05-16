"""
Data Loader - Support untuk berbagai sumber data broker
Mendukung: CSV, MetaTrader 5, Yahoo Finance, dan lainnya
"""

import pandas as pd
import numpy as np
from typing import Optional
from pathlib import Path
from datetime import datetime


class DataLoader:
    """
    Universal data loader untuk berbagai format dan broker
    """

    @staticmethod
    def load_csv(
        filepath: str,
        time_col: str = 'timestamp',
        open_col: str = 'open',
        high_col: str = 'high',
        low_col: str = 'low',
        close_col: str = 'close',
        volume_col: str = 'volume',
        timeframe: str = 'H1'
    ) -> pd.DataFrame:
        """
        Load data dari CSV file

        Parameters:
        -----------
        filepath : str
            Path ke file CSV
        time_col : str
            Nama kolom timestamp (default: 'timestamp')
        open_col, high_col, low_col, close_col : str
            Nama kolom OHLC
        volume_col : str
            Nama kolom volume
        timeframe : str
            Timeframe data ('M5', 'H1', 'H4', 'D1')
        """
        # Try different encodings for MT4/MT5 export
        try:
            df = pd.read_csv(filepath, encoding='utf-16')
        except:
            try:
                df = pd.read_csv(filepath, encoding='utf-16-le')
            except:
                try:
                    df = pd.read_csv(filepath, encoding='utf-8-sig')
                except:
                    df = pd.read_csv(filepath)

        # Check if this is MT4 format (YYYY.MM.DD HH:MM)
        if len(df.columns) == 7:
            # MT4 format: date, open, high, low, close, volume, spread
            df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'spread']
        elif len(df.columns) == 6:
            # Format: date, open, high, low, close, volume
            df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        else:
            # Rename columns if needed
            rename_map = {
                time_col: 'timestamp',
                open_col: 'open',
                high_col: 'high',
                low_col: 'low',
                close_col: 'close',
                volume_col: 'volume'
            }

            # Handle common column names
            if 'time' in df.columns and 'timestamp' not in df.columns:
                rename_map['time'] = 'timestamp'
            if 'date' in df.columns and 'timestamp' not in df.columns:
                rename_map['date'] = 'timestamp'
            if 'datetime' in df.columns and 'timestamp' not in df.columns:
                rename_map['datetime'] = 'timestamp'

            df.rename(columns=rename_map, inplace=True)

        # Parse timestamp - MT4 format: YYYY.MM.DD HH:MM
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y.%m.%d %H:%M')
        except:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            except:
                pass

        df.set_index('timestamp', inplace=True)

        # Select and order OHLCV columns
        cols = ['open', 'high', 'low', 'close']
        if 'volume' in df.columns:
            cols.append('volume')

        df = df[[c for c in cols if c in df.columns]]
        df = df.dropna()

        return df

    @staticmethod
    def load_mt5_data(
        filepath: str,
        timeframe: str = 'H1'
    ) -> pd.DataFrame:
        """
        Load data dari MetaTrader 5 export
        Format MT5: Date, Time, Open, High, Low, Close, Volume
        """
        df = pd.read_csv(filepath)

        # MT5 format usually has Date and Time separate
        if 'Date' in df.columns and 'Time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        elif 'Date' in df.columns:
            df['timestamp'] = pd.to_datetime(df['Date'])
        elif 'datetime' in df.columns:
            df['timestamp'] = pd.to_datetime(df['datetime'])
        else:
            df['timestamp'] = pd.to_datetime(df.iloc[:, 0])

        df.set_index('timestamp', inplace=True)

        # Standardize column names for MT5
        rename_map = {}
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ['open', 'o']:
                rename_map[col] = 'open'
            elif col_lower in ['high', 'h']:
                rename_map[col] = 'high'
            elif col_lower in ['low', 'l']:
                rename_map[col] = 'low'
            elif col_lower in ['close', 'c']:
                rename_map[col] = 'close'
            elif col_lower in ['volume', 'vol', 'v']:
                rename_map[col] = 'volume'

        df.rename(columns=rename_map, inplace=True)
        df = df[['open', 'high', 'low', 'close'] + [c for c in ['volume'] if c in df.columns]]
        df = df.dropna()

        return df

    @staticmethod
    def resample(
        df: pd.DataFrame,
        timeframe: str
    ) -> pd.DataFrame:
        """
        Resample data ke timeframe yang diinginkan

        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe dengan index timestamp
        timeframe : str
            Target timeframe ('M5', 'M15', 'M30', 'H1', 'H4', 'D1', 'W1')
        """
        freq_map = {
            'M1': '1min',
            'M5': '5min',
            'M15': '15min',
            'M30': '30min',
            'H1': '1h',
            'H4': '4h',
            'D1': '1d',
            'W1': '1w'
        }

        freq = freq_map.get(timeframe, timeframe)

        resampled = df.resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last'
        })

        if 'volume' in df.columns:
            resampled['volume'] = df['volume'].resample(freq).sum()

        return resampled.dropna()

    @staticmethod
    def validate_data(df: pd.DataFrame) -> dict:
        """
        Validasi data untuk backtesting

        Returns:
        --------
        dict : Validation results
        """
        checks = {
            'has_data': len(df) > 0,
            'has_ohlc': all(col in df.columns for col in ['open', 'high', 'low', 'close']),
            'has_volume': 'volume' in df.columns,
            'no_gaps': True,
            'no_duplicates': not df.index.duplicated().any(),
            'valid_ohlc': (df['high'] >= df['low']).all() and
                          (df['high'] >= df['open']).all() and
                          (df['high'] >= df['close']).all() and
                          (df['low'] <= df['open']).all() and
                          (df['low'] <= df['close']).all(),
            'price_positive': (df['close'] > 0).all()
        }

        # Check for gaps (consecutive timestamps should be close)
        if len(df) > 1:
            time_diff = df.index.to_series().diff().dropna()
            median_diff = time_diff.median()
            large_gaps = time_diff[time_diff > median_diff * 3]
            checks['no_gaps'] = len(large_gaps) < len(df) * 0.1  # Allow 10% gaps

        checks['all_passed'] = all(v for k, v in checks.items() if k != 'has_volume')

        return checks

    @staticmethod
    def prepare_for_backtest(
        h1_path: str,
        m5_path: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> tuple:
        """
        Load dan prepare data untuk backtest

        Returns:
        --------
        tuple : (h1_data, m5_data)
        """
        print("Loading H1 data...")

        # Try different formats
        if 'mt5' in h1_path.lower() or 'metatrader' in h1_path.lower():
            h1_data = DataLoader.load_mt5_data(h1_path)
        else:
            h1_data = DataLoader.load_csv(h1_path)

        # Filter by date if specified
        if start_date:
            h1_data = h1_data[h1_data.index >= start_date]
        if end_date:
            h1_data = h1_data[h1_data.index <= end_date]

        # Validate
        h1_checks = DataLoader.validate_data(h1_data)
        if not h1_checks['all_passed']:
            print(f"Warning: H1 data validation issues: {h1_checks}")

        print(f"H1 data loaded: {len(h1_data):,} candles")
        print(f"Period: {h1_data.index[0]} to {h1_data.index[-1]}")

        # Load or generate M5 data
        if m5_path:
            print("Loading M5 data...")
            m5_data = DataLoader.load_csv(m5_path)
        else:
            print("Resampling H1 to M5...")
            m5_data = DataLoader.resample(h1_data, 'M5')

        print(f"M5 data: {len(m5_data):,} candles")

        return h1_data, m5_data


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def load_and_run(
    h1_file: str,
    m5_file: str = None,
    start_date: str = "2021-01-01",
    end_date: str = "2026-01-01",
    **backtest_kwargs
):
    """
    Load data dan run backtest dalam satu langkah

    Usage:
        from data_loader import load_and_run
        results = load_and_run("data/XAUUSD_H1.csv", start_date="2023-01-01")
    """
    from backtest_engine import BacktestConfig, MultiTimeframeBacktester

    # Load data
    h1_data, m5_data = DataLoader.prepare_for_backtest(
        h1_file, m5_file, start_date, end_date
    )

    # Create config
    config = BacktestConfig(
        symbol="XAUUSD",
        start_date=start_date,
        end_date=end_date,
        **{k: v for k, v in backtest_kwargs.items() if hasattr(BacktestConfig, k)}
    )

    # Run backtest
    backtester = MultiTimeframeBacktester(config)
    results = backtester.run(h1_data, m5_data)

    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("""
Usage: python data_loader.py <csv_file> [m5_file]

Load dan validate data untuk backtesting XAU/USD

Examples:
  python data_loader.py XAUUSD_H1.csv
  python data_loader.py XAUUSD_H1.csv XAUUSD_M5.csv
  python data_loader.py "data/XAUUSD_H1.csv" --start 2023-01-01 --end 2025-12-31
        """)
        sys.exit(1)

    h1_path = sys.argv[1]
    m5_path = sys.argv[2] if len(sys.argv) > 2 else None

    h1_data, m5_data = DataLoader.prepare_for_backtest(h1_path, m5_path)

    print("\nData validation:")
    print(f"H1: {DataLoader.validate_data(h1_data)}")
    print(f"M5: {DataLoader.validate_data(m5_data)}")