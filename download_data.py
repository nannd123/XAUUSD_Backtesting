"""
XAU/USD Data Downloader - Multiple Sources
==========================================

Due to Yahoo Finance limitations (only 730 days of intraday data),
this script supports multiple data sources:

1. Yahoo Finance (only for recent data)
2. MetaTrader 5 Export
3. Synthetic Data Generator

For historical 2016-2020 data, please use:
- MT4/MT5 History Export
- TradingView Download
- Broker's data feed
- Alpha Vantage API
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DataDownloader:
    """Multi-source data downloader"""

    @staticmethod
    def download_yahoo_recent(symbol: str = "GC=F", days_back: int = 60) -> pd.DataFrame:
        """Download recent data from Yahoo Finance (max ~730 days)"""
        try:
            import yfinance as yf
            from datetime import datetime, timedelta

            ticker = yf.Ticker(symbol)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)

            df = ticker.history(start=start_date, end=end_date, interval="1h", auto_adjust=True)

            if df.empty:
                print(f"No Yahoo Finance data for {symbol}")
                return pd.DataFrame()

            df = df.reset_index()
            df.columns = [col.lower() for col in df.columns]
            df.rename(columns={'index': 'timestamp'}, inplace=True)

            return df

        except Exception as e:
            print(f"Yahoo Finance error: {e}")
            return pd.DataFrame()

    @staticmethod
    def load_broker_csv(filepath: str, h1_col: str = 'high', low_col: str = 'low',
                        open_col: str = 'open', close_col: str = 'close',
                        vol_col: str = 'volume', time_col: str = 'timestamp') -> pd.DataFrame:
        """
        Load data from broker CSV export

        Supports:
        - MetaTrader 4/5 Export
        - TradingView Export
        - Generic OHLCV format

        Parameters:
        -----------
        filepath : str
            Path to CSV file
        h1_col, low_col, open_col, close_col, vol_col, time_col : str
            Column names in your CSV
        """
        df = pd.read_csv(filepath)

        # Auto-detect column names
        rename_map = {}

        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ['timestamp', 'time', 'date', 'datetime']:
                rename_map[col] = 'timestamp'
            elif col_lower in ['open', 'o']:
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

        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)

        # Keep only OHLCV columns
        cols = ['open', 'high', 'low', 'close']
        if 'volume' in df.columns:
            cols.append('volume')

        df = df[[c for c in cols if c in df.columns]]
        df = df.dropna()

        return df

    @staticmethod
    def resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Resample to different timeframe"""
        freq_map = {
            'M1': '1min', 'M5': '5min', 'M15': '15min', 'M30': '30min',
            'H1': '1h', 'H4': '4h', 'D1': '1d', 'W1': '1w'
        }

        freq = freq_map.get(timeframe, timeframe)
        if timeframe not in freq_map:
            print(f"Unknown timeframe '{timeframe}', using '{freq}'")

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
    def generate_synthetic(
        start_date: str = "2016-01-01",
        end_date: str = "2020-12-31",
        timeframe: str = "1h",
        initial_price: float = 1250.0
    ) -> pd.DataFrame:
        """
        Generate synthetic XAU/USD data with realistic characteristics

        Good for strategy development and testing.
        For real backtesting, use actual historical data.
        """
        print(f"Generating synthetic data: {start_date} to {end_date}")
        print(f"Timeframe: {timeframe}")

        freq_map = {
            'M5': '5min', 'M15': '15min', 'M30': '30min',
            'H1': '1h', 'H4': '4h', 'D1': '1d'
        }

        freq = freq_map.get(timeframe, timeframe)
        dates = pd.date_range(start=start_date, end=end_date, freq=freq)

        np.random.seed(42)

        n = len(dates)
        print(f"Generating {n:,} candles...")

        # Realistic price evolution
        base_price = initial_price
        prices = [base_price]

        # Market phases: trending, ranging, volatile
        phase_length = n // 5
        phases = []

        for i in range(5):
            phase_type = np.random.choice(['trend_up', 'trend_down', 'range', 'volatile'])
            strength = np.random.uniform(0.0005, 0.002)
            phases.extend([(phase_type, strength)] * phase_length)

        # Ensure correct length
        phases = phases[:n]

        for i in range(1, n):
            phase_type, strength = phases[i]

            if phase_type == 'trend_up':
                change = np.random.normal(0.0003, strength)
            elif phase_type == 'trend_down':
                change = np.random.normal(-0.0003, strength)
            elif phase_type == 'volatile':
                change = np.random.normal(0, strength * 1.5)
            else:  # range
                change = np.random.normal(0, strength * 0.5)

            prices.append(prices[-1] * (1 + change))

        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            spread = close * np.random.uniform(0.0002, 0.0004)
            volatility = close * np.random.uniform(0.001, 0.003)

            open_price = close + np.random.normal(0, volatility * 0.3)
            high = max(open_price, close) + np.random.uniform(0, volatility)
            low = min(open_price, close) - np.random.uniform(0, volatility)
            volume = np.random.randint(5000, 50000)

            data.append({
                'timestamp': date,
                'open': round(open_price, 2),
                'high': round(high, 2),
                'low': round(low, 2),
                'close': round(close, 2),
                'volume': volume
            })

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)

        return df


def main():
    """Interactive data download"""
    print("""
============================================================
     XAU/USD Historical Data Downloader
============================================================

Available Options:
  [1] Download RECENT data from Yahoo Finance
      - Limited to ~730 days (2 years)
      - Good for testing recent strategies

  [2] Generate SYNTHETIC data (2016-2020)
      - Realistic price movements
      - Good for strategy development
      - NOT for real trading decisions

  [3] Load BROKER CSV data
      - Use your MT4/MT5/TradingView export
      - Supports most common formats

  [4] Convert timeframe (e.g., H1 -> M5)
      - Resample existing data

Select option (1-4):
    """)

    choice = input("Enter choice: ").strip() or "2"
    downloader = DataDownloader()

    if choice == "1":
        days = input("Days back (default=60): ").strip()
        days = int(days) if days else 60

        df = downloader.download_yahoo_recent(days_back=days)
        if not df.empty:
            df.to_csv('data/xauusd_yahoo_recent.csv', index=False)
            print(f"Saved: data/xauusd_yahoo_recent.csv")

    elif choice == "2":
        df = downloader.generate_synthetic(
            start_date="2016-01-01",
            end_date="2020-12-31",
            timeframe="1h",
            initial_price=1250.0
        )

        df.reset_index().to_csv('data/xauusd_synthetic_2016_2020.csv', index=False)
        print(f"Saved: data/xauusd_synthetic_2016_2020.csv ({len(df):,} candles)")

        # Also generate M5
        print("\nGenerating M5 data...")
        m5_df = downloader.resample(df, 'M5')
        m5_df.reset_index().to_csv('data/xauusd_synthetic_M5_2016_2020.csv', index=False)
        print(f"Saved: data/xauusd_synthetic_M5_2016_2020.csv ({len(m5_df):,} candles)")

    elif choice == "3":
        filepath = input("Enter CSV file path: ").strip()
        if filepath:
            df = downloader.load_broker_csv(filepath)
            df.reset_index().to_csv('data/xauusd_broker.csv', index=False)
            print(f"Loaded: {len(df):,} candles")

    elif choice == "4":
        filepath = input("Enter source CSV file: ").strip()
        tf = input("Target timeframe (M5/M15/H1/H4/D1): ").strip()

        if filepath and tf:
            df = downloader.load_broker_csv(filepath)
            resampled = downloader.resample(df, tf)
            resampled.reset_index().to_csv(f'data/xauusd_{tf}.csv', index=False)
            print(f"Resampled to {tf}: {len(resampled):,} candles")

    print("\nDone!")


if __name__ == "__main__":
    main()