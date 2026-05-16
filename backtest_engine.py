"""
XAU/USD Backtesting System
=========================
Trading Methodology:
1. SNR identification on H1 with minimum 2 retests
2. M5 confirmation via price action (engulfing, structure break)
3. Entry with RR 1:2, limit order at RBS/SBR, SL at H1 liquidity
4. Liquidity heatmap for confluence

Author: Trading Bot
Date: 2026-05-16
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# ENUMS & DATA CLASSES
# ============================================================================

class TradeDirection(Enum):
    LONG = "long"
    SHORT = "short"


class SignalType(Enum):
    ENGULFING_BULLISH = "engulfing_bullish"
    ENGULFING_BEARISH = "engulfing_bearish"
    STRUCTURE_BREAK_HIGH = "structure_break_high"
    STRUCTURE_BREAK_LOW = "structure_break_low"
    SNR_RETEST = "snr_retest"
    LIQUIDITY_SWEEP = "liquidity_sweep"


@dataclass
class OHLC:
    """Candlestick data structure"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class SNRLevel:
    """Support/Resistance level"""
    price: float
    strength: int = 1  # Number of touches
    is_support: bool = True
    touch_history: List[datetime] = field(default_factory=list)
    volume_at_formation: float = 0.0
    is_validated: bool = False


@dataclass
class LiquidityZone:
    """Liquidity pool zone"""
    low: float
    high: float
    volume_profile: float = 0.0
    is_buy_side: bool = True
    hit_count: int = 0


@dataclass
class TradeSetup:
    """Trading setup parameters"""
    direction: TradeDirection
    entry_price: float
    stop_loss: float
    take_profit: float
    sl_distance: float
    tp_distance: float
    rr_ratio: float
    snr_level: SNRLevel
    confirmation_type: SignalType
    m5_timestamp: datetime
    h1_timestamp: datetime
    confidence_score: float = 0.0


@dataclass
class TradeResult:
    """Trade execution result"""
    entry_time: datetime
    exit_time: Optional[datetime]
    direction: TradeDirection
    entry_price: float
    exit_price: Optional[float]
    stop_loss: float
    take_profit: float
    pnl_points: float
    pnl_percent: float
    exit_reason: str
    setup_quality: float
    r_confirmed: bool = False
    rbs_sbr_price: float = 0.0
    liquidity_sweep_detected: bool = False


@dataclass
class BacktestConfig:
    """Backtesting configuration"""
    symbol: str = "XAUUSD"
    start_date: str = "2021-01-01"
    end_date: str = "2026-01-01"
    initial_capital: float = 10000.0
    risk_per_trade: float = 1.0  # Percentage
    snr_min_retests: int = 2
    snr_tolerance: float = 0.0005  # 0.05% tolerance for SNR matching
    engulfing_min_size_ratio: float = 1.5  # Engulfing candle must be 1.5x previous
    structure_break_threshold: float = 0.0002  # 0.02% break threshold
    risk_reward_target: float = 2.0
    max_spread_points: float = 3.0  # Max spread for XAU/USD
    commission: float = 0.0  # Commission per trade
    slippage: float = 0.5  # Slippage in points


# ============================================================================
# SNR (SUPPORT/RESISTANCE) DETECTION ENGINE
# ============================================================================

class SNRDetector:
    """
    Detects Support and Resistance levels using swing detection.
    A valid SNR requires minimum 2 retests for confirmation.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.swing_highs: List[int] = []
        self.swing_lows: List[int] = []
        self.snr_levels: List[SNRLevel] = []

    def find_swing_points(self, highs: np.ndarray, lows: np.ndarray,
                          lookback: int = 50) -> Tuple[List[int], List[int]]:
        """Find swing high and swing low points"""
        highs_list = []
        lows_list = []

        for i in range(lookback, len(highs) - lookback):
            is_swing_high = True
            is_swing_low = True

            # Check swing high
            for j in range(i - lookback, i + lookback + 1):
                if j != i and highs[j] >= highs[i]:
                    is_swing_high = False
                    break

            # Check swing low
            for j in range(i - lookback, i + lookback + 1):
                if j != i and lows[j] <= lows[i]:
                    is_swing_low = False
                    break

            if is_swing_high:
                highs_list.append(i)
            if is_swing_low:
                lows_list.append(i)

        return highs_list, lows_list

    def detect_snr_levels(self, df: pd.DataFrame, lookback: int = 50) -> List[SNRLevel]:
        """
        Detect SNR levels from price data.
        Returns only levels that have been retested minimum 2 times.
        """
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        timestamps = df.index

        swing_highs, swing_lows = self.find_swing_points(highs, lows, lookback)

        # Group swing points into SNR levels
        snr_levels = []
        tolerance = self.config.snr_tolerance

        for idx in swing_highs:
            price = highs[idx]
            found_level = None

            for level in snr_levels:
                if abs(level.price - price) / price < tolerance:
                    found_level = level
                    break

            if found_level:
                found_level.strength += 1
                found_level.touch_history.append(timestamps[idx])
            else:
                snr_levels.append(SNRLevel(
                    price=price,
                    strength=1,
                    is_support=False,
                    touch_history=[timestamps[idx]]
                ))

        for idx in swing_lows:
            price = lows[idx]
            found_level = None

            for level in snr_levels:
                if abs(level.price - price) / price < tolerance:
                    found_level = level
                    break

            if found_level:
                found_level.strength += 1
                found_level.touch_history.append(timestamps[idx])
            else:
                snr_levels.append(SNRLevel(
                    price=price,
                    strength=1,
                    is_support=True,
                    touch_history=[timestamps[idx]]
                ))

        # Filter to only validated levels (min retests)
        validated = [level for level in snr_levels
                     if level.strength >= self.config.snr_min_retests]

        # Sort by strength (most touched = strongest)
        validated.sort(key=lambda x: x.strength, reverse=True)

        self.snr_levels = validated
        return validated

    def get_nearest_snr(self, price: float, direction: str = "above") -> Optional[SNRLevel]:
        """Get nearest SNR level above or below price"""
        valid_levels = [l for l in self.snr_levels if l.strength >= self.config.snr_min_retests]

        if direction == "above":
            candidates = [l for l in valid_levels if l.price >= price]
            if candidates:
                return min(candidates, key=lambda x: x.price)
        else:
            candidates = [l for l in valid_levels if l.price <= price]
            if candidates:
                return max(candidates, key=lambda x: x.price)

        return None


# ============================================================================
# PRICE ACTION DETECTION ENGINE
# ============================================================================

class PriceActionDetector:
    """
    Detects price action patterns for entry confirmation:
    - Engulfing candles (bullish/bearish)
    - Structure breaks (break of structure on M5)
    """

    def __init__(self, config: BacktestConfig):
        self.config = config

    def detect_engulfing(self, df: pd.DataFrame, current_idx: int) -> Optional[SignalType]:
        """
        Detect engulfing candle pattern.
        Returns signal type if engulfing is detected, None otherwise.
        """
        if current_idx < 2:
            return None

        current = df.iloc[current_idx]
        previous = df.iloc[current_idx - 1]
        before_previous = df.iloc[current_idx - 2]

        current_bullish = current['close'] > current['open']
        current_bearish = current['close'] < current['open']
        previous_bullish = previous['close'] > previous['open']
        previous_bearish = previous['close'] < previous['open']

        current_range = current['high'] - current['low']
        previous_range = previous['high'] - previous['low']

        # Minimum size ratio check
        if previous_range == 0:
            return None

        size_ratio = current_range / previous_range
        if size_ratio < self.config.engulfing_min_size_ratio:
            return None

        # Bullish Engulfing
        if (previous_bearish and current_bullish and
            current['open'] <= previous['low'] and
            current['close'] >= previous['high']):
            return SignalType.ENGULFING_BULLISH

        # Bearish Engulfing
        if (previous_bullish and current_bearish and
            current['open'] >= previous['high'] and
            current['close'] <= previous['low']):
            return SignalType.ENGULFING_BEARISH

        return None

    def detect_structure_break(self, df: pd.DataFrame, current_idx: int,
                              lookback: int = 20) -> Optional[SignalType]:
        """
        Detect break of structure on M5.
        Returns signal type if structure break is detected.
        """
        if current_idx < lookback:
            return None

        current = df.iloc[current_idx]
        current_high = current['high']
        current_low = current['low']
        current_close = current['close']

        # Calculate recent swing highs and lows
        highs = df['high'].iloc[current_idx - lookback:current_idx].values
        lows = df['low'].iloc[current_idx - lookback:current_idx].values

        recent_high = np.max(highs)
        recent_low = np.min(lows)

        threshold = self.config.structure_break_threshold

        # Break of Structure High (bullish)
        if current_close > recent_high * (1 + threshold):
            return SignalType.STRUCTURE_BREAK_HIGH

        # Break of Structure Low (bearish)
        if current_close < recent_low * (1 - threshold):
            return SignalType.STRUCTURE_BREAK_LOW

        return None

    def detect_liquidity_sweep(self, df: pd.DataFrame, current_idx: int,
                              h1_snr: Optional[SNRLevel] = None) -> bool:
        """
        Detect liquidity sweep (wicks beyond key levels).
        Used for confluence in trade confirmation.
        """
        if current_idx < 2 or h1_snr is None:
            return False

        current = df.iloc[current_idx]
        previous = df.iloc[current_idx - 1]

        # Check for wicks beyond H1 SNR level
        snr_price = h1_snr.price
        tolerance = self.config.snr_tolerance

        # Upper wick sweep (bearish)
        if previous['high'] > snr_price * (1 + tolerance) and \
           current['close'] < snr_price:
            return True

        # Lower wick sweep (bullish)
        if previous['low'] < snr_price * (1 - tolerance) and \
           current['close'] > snr_price:
            return True

        return False


# ============================================================================
# LIQUIDITY HEATMAP ENGINE
# ============================================================================

class LiquidityHeatmap:
    """
    Generates liquidity heatmap showing areas of high volume/opacity.
    Used for confluence in trade direction.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.zones: List[LiquidityZone] = []

    def generate_volume_profile(self, df: pd.DataFrame, bins: int = 100) -> np.ndarray:
        """Generate volume profile (TPO-style)"""
        highs = df['high'].values
        lows = df['low'].values
        volumes = df['volume'].values if 'volume' in df.columns else np.ones(len(df))

        price_min = np.min(lows)
        price_max = np.max(highs)
        price_range = price_max - price_min

        bin_edges = np.linspace(price_min, price_max, bins + 1)
        profile = np.zeros(bins)

        for i in range(len(df)):
            price = (highs[i] + lows[i]) / 2
            bin_idx = int((price - price_min) / price_range * (bins - 1))
            bin_idx = max(0, min(bins - 1, bin_idx))
            profile[bin_idx] += volumes[i]

        return profile

    def detect_liquidity_zones(self, df: pd.DataFrame, threshold_percentile: float = 80) -> List[LiquidityZone]:
        """
        Detect liquidity zones from volume profile.
        Returns zones sorted by volume (highest first).
        """
        profile = self.generate_volume_profile(df)
        threshold = np.percentile(profile, threshold_percentile)

        zones = []
        in_zone = False
        zone_start = 0

        price_min = df['low'].min()
        price_max = df['high'].max()
        bins = len(profile)
        price_per_bin = (price_max - price_min) / bins

        for i, vol in enumerate(profile):
            if vol >= threshold and not in_zone:
                zone_start = i
                in_zone = True
            elif vol < threshold and in_zone:
                zone_low = price_min + zone_start * price_per_bin
                zone_high = price_min + i * price_per_bin
                avg_volume = np.mean(profile[zone_start:i]) if i > zone_start else vol

                zones.append(LiquidityZone(
                    low=zone_low,
                    high=zone_high,
                    volume_profile=avg_volume,
                    is_buy_side=vol > np.mean(profile)
                ))
                in_zone = False

        zones.sort(key=lambda x: x.volume_profile, reverse=True)
        self.zones = zones
        return zones

    def get_liquidity_at_price(self, price: float) -> Optional[LiquidityZone]:
        """Get liquidity zone containing the given price"""
        for zone in self.zones:
            if zone.low <= price <= zone.high:
                return zone
        return None

    def is_near_liquidity(self, price: float, tolerance_pct: float = 0.001) -> bool:
        """Check if price is near a liquidity zone"""
        for zone in self.zones:
            if abs(price - zone.low) / price < tolerance_pct or \
               abs(price - zone.high) / price < tolerance_pct:
                return True
        return False


# ============================================================================
# TRADING ENGINE - MAIN EXECUTION
# ============================================================================

class TradingEngine:
    """
    Main trading engine that implements the complete methodology:
    1. SNR detection on H1
    2. M5 confirmation via price action
    3. Entry execution with RR 1:2
    4. Liquidity heatmap confluence
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.snr_detector = SNRDetector(config)
        self.pa_detector = PriceActionDetector(config)
        self.heatmap = LiquidityHeatmap(config)
        self.trades: List[TradeResult] = []
        self.pending_orders: List[Dict] = []
        self.capital = config.initial_capital
        self.equity_curve: List[float] = [self.capital]

    def calculate_trend(self, df: pd.DataFrame, period: int = 50) -> str:
        """Calculate trend direction using moving average"""
        if len(df) < period:
            return "ranging"

        ma_fast = df['close'].rolling(window=20).mean()
        ma_slow = df['close'].rolling(window=50).mean()

        if ma_fast.iloc[-1] > ma_slow.iloc[-1] * 1.001:
            return "bullish"
        elif ma_fast.iloc[-1] < ma_slow.iloc[-1] * 0.999:
            return "bearish"
        return "ranging"

    def identify_trade_setup(self, h1_df: pd.DataFrame, m5_df: pd.DataFrame,
                            h1_idx: int, m5_idx: int) -> Optional[TradeSetup]:
        """
        Identify trade setup based on methodology:
        1. Check SNR touch on H1
        2. Confirm with M5 price action
        3. Validate with liquidity
        """
        h1_current = h1_df.iloc[h1_idx]
        m5_current = m5_df.iloc[m5_idx]

        h1_price = h1_current['close']
        m5_price = m5_current['close']

        # Step 1: Get current trend on H1
        trend = self.calculate_trend(h1_df)

        # Step 2: Find nearest SNR on H1
        snr_above = self.snr_detector.get_nearest_snr(h1_price, "above")
        snr_below = self.snr_detector.get_nearest_snr(h1_price, "below")

        # Step 3: Check if price is touching/retesting SNR
        tolerance = self.config.snr_tolerance
        snr_touch = None
        direction = None

        if snr_above and abs(h1_price - snr_above.price) / h1_price < tolerance * 5:
            snr_touch = snr_above
            direction = TradeDirection.SHORT if trend == "bearish" else TradeDirection.LONG
        elif snr_below and abs(h1_price - snr_below.price) / h1_price < tolerance * 5:
            snr_touch = snr_below
            direction = TradeDirection.LONG if trend == "bullish" else TradeDirection.SHORT

        if snr_touch is None or direction is None:
            return None

        # Step 4: Check M5 for confirmation
        signal_type = self.pa_detector.detect_engulfing(m5_df, m5_idx)
        if signal_type is None:
            signal_type = self.pa_detector.detect_structure_break(m5_df, m5_idx)

        if signal_type is None:
            return None

        # Step 5: Validate direction matches signal
        valid_signal = False
        if direction == TradeDirection.LONG and signal_type in [SignalType.ENGULFING_BULLISH, SignalType.STRUCTURE_BREAK_HIGH]:
            valid_signal = True
        elif direction == TradeDirection.SHORT and signal_type in [SignalType.ENGULFING_BEARISH, SignalType.STRUCTURE_BREAK_LOW]:
            valid_signal = True

        if not valid_signal:
            return None

        # Step 6: Calculate entry, SL, TP
        m5_high = m5_current['high']
        m5_low = m5_current['low']

        # Find RBS/SBR (Recent Big Stop / Recent Big Run) on M5
        m5_swing_highs, m5_swing_lows = self.snr_detector.find_swing_points(
            m5_df['high'].values, m5_df['low'].values, lookback=10
        )

        if direction == TradeDirection.LONG:
            # Entry at break of M5 swing low (support)
            if len(m5_swing_lows) > 0:
                entry_idx = m5_swing_lows[-1]
                entry_price = m5_df.iloc[entry_idx]['low']
            else:
                entry_price = m5_low

            # SL at previous M5 swing high (H1 liquidity area)
            if len(m5_swing_highs) > 0:
                sl_price = m5_df.iloc[m5_swing_highs[-1]]['high']
            else:
                sl_price = m5_high

            # TP before next H1 SNR
            if snr_above:
                tp_price = snr_above.price * 0.999  # Just before SNR
            else:
                tp_price = entry_price + (entry_price - sl_price) * self.config.risk_reward_target

        else:  # SHORT
            if len(m5_swing_highs) > 0:
                entry_idx = m5_swing_highs[-1]
                entry_price = m5_df.iloc[entry_idx]['high']
            else:
                entry_price = m5_high

            if len(m5_swing_lows) > 0:
                sl_price = m5_df.iloc[m5_swing_lows[-1]]['low']
            else:
                sl_price = m5_low

            if snr_below:
                tp_price = snr_below.price * 1.001
            else:
                tp_price = entry_price - (sl_price - entry_price) * self.config.risk_reward_target

        sl_distance = abs(entry_price - sl_price)
        tp_distance = abs(entry_price - tp_price)
        rr_ratio = tp_distance / sl_distance if sl_distance > 0 else 0

        # Step 7: Calculate confidence score
        confidence = 0.5
        confidence += min(snr_touch.strength * 0.1, 0.3)  # SNR strength
        confidence += 0.2 if signal_type in [SignalType.ENGULFING_BULLISH, SignalType.ENGULFING_BEARISH] else 0.1
        confidence += 0.1 if self.heatmap.is_near_liquidity(entry_price) else 0

        return TradeSetup(
            direction=direction,
            entry_price=entry_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            sl_distance=sl_distance,
            tp_distance=tp_distance,
            rr_ratio=rr_ratio,
            snr_level=snr_touch,
            confirmation_type=signal_type,
            m5_timestamp=m5_df.index[m5_idx],
            h1_timestamp=h1_df.index[h1_idx],
            confidence_score=min(confidence, 1.0)
        )

    def execute_trade(self, setup: TradeSetup, df: pd.DataFrame, start_idx: int) -> TradeResult:
        """Execute trade based on setup and track results"""
        entry_price = setup.entry_price
        sl_price = setup.stop_loss
        tp_price = setup.take_profit
        direction = setup.direction

        entry_time = None
        exit_time = None
        exit_price = None
        exit_reason = "timeout"

        # Simulate trade execution
        for i in range(start_idx, len(df)):
            current = df.iloc[i]
            price = current['close']
            timestamp = df.index[i]

            # Entry execution
            if entry_time is None:
                if direction == TradeDirection.LONG:
                    if price <= entry_price:
                        entry_time = timestamp
                        entry_price = entry_price - self.config.slippage * 0.01
                    elif price > entry_price + 0.01:  # Price moved away
                        continue
                else:
                    if price >= entry_price:
                        entry_time = timestamp
                        entry_price = entry_price + self.config.slippage * 0.01
                    elif price < entry_price - 0.01:
                        continue

            # Check SL/TP hit
            if entry_time is not None:
                if direction == TradeDirection.LONG:
                    if price <= sl_price:
                        exit_price = sl_price
                        exit_time = timestamp
                        exit_reason = "stop_loss"
                        break
                    elif price >= tp_price:
                        exit_price = tp_price
                        exit_time = timestamp
                        exit_reason = "take_profit"
                        break
                else:
                    if price >= sl_price:
                        exit_price = sl_price
                        exit_time = timestamp
                        exit_reason = "stop_loss"
                        break
                    elif price <= tp_price:
                        exit_price = tp_price
                        exit_time = timestamp
                        exit_reason = "take_profit"
                        break

            # Timeout after 100 bars
            if i - start_idx > 100:
                exit_reason = "timeout"
                exit_price = price
                exit_time = timestamp
                break

        # Calculate P&L
        if entry_time is not None and exit_price is not None:
            if direction == TradeDirection.LONG:
                pnl_points = exit_price - entry_price
            else:
                pnl_points = entry_price - exit_price
            pnl_percent = (pnl_points / entry_price) * 100
        else:
            pnl_points = 0
            pnl_percent = 0

        return TradeResult(
            entry_time=entry_time or df.index[start_idx],
            exit_time=exit_time,
            direction=direction,
            entry_price=entry_price,
            exit_price=exit_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            pnl_points=pnl_points,
            pnl_percent=pnl_percent,
            exit_reason=exit_reason,
            setup_quality=setup.confidence_score,
            liquidity_sweep_detected=False
        )


# ============================================================================
# MULTI-TIMEFRAME BACKTESTER
# ============================================================================

class MultiTimeframeBacktester:
    """
    Orchestrates the backtesting process across multiple timeframes.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.engine = TradingEngine(config)
        self.results: List[TradeResult] = []

    def run(self, h1_data: pd.DataFrame, m5_data: pd.DataFrame) -> pd.DataFrame:
        """
        Run backtest on H1 and M5 data.
        """
        print(f"Starting backtest for {self.config.symbol}")
        print(f"Period: {self.config.start_date} to {self.config.end_date}")
        print(f"Initial Capital: ${self.config.initial_capital:,.2f}")

        # Pre-scan H1 for SNR levels (rolling window)
        window_size = 200  # bars lookback for SNR

        for i in range(window_size, len(h1_data) - 10):
            # Update SNR levels for current window
            window_start = max(0, i - window_size)
            h1_window = h1_data.iloc[window_start:i+1]

            self.engine.snr_detector.detect_snr_levels(h1_window)

            # Update liquidity heatmap
            self.engine.heatmap.detect_liquidity_zones(h1_window)

            # Find corresponding M5 data
            h1_timestamp = h1_data.index[i]
            m5_mask = m5_data.index >= h1_timestamp
            if not m5_mask.any():
                continue

            m5_start_idx = m5_data[m5_mask].index[0]
            m5_start_position = m5_data.index.get_loc(m5_start_idx)

            # Scan M5 for setups
            for j in range(max(0, m5_start_position - 60), m5_start_position + 12):
                if j >= len(m5_data) - 12:
                    break

                m5_window = m5_data.iloc[max(0, j-20):j+1]
                setup = self.engine.identify_trade_setup(h1_data, m5_data, i, j)

                if setup and setup.rr_ratio >= self.config.risk_reward_target:
                    # Check spread
                    spread = m5_data.iloc[j]['high'] - m5_data.iloc[j]['low']
                    if spread > self.config.max_spread_points:
                        continue

                    # Execute trade
                    result = self.engine.execute_trade(setup, m5_data, j)
                    self.results.append(result)

        return self._generate_report()

    def _generate_report(self) -> pd.DataFrame:
        """Generate backtest report"""
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame([{
            'entry_time': r.entry_time,
            'exit_time': r.exit_time,
            'direction': r.direction.value,
            'entry_price': r.entry_price,
            'exit_price': r.exit_price,
            'pnl_points': r.pnl_points,
            'pnl_percent': r.pnl_percent,
            'exit_reason': r.exit_reason,
            'setup_quality': r.setup_quality
        } for r in self.results])

        # Calculate metrics
        total_trades = len(df)
        wins = len(df[df['pnl_points'] > 0])
        losses = len(df[df['pnl_points'] <= 0])
        win_rate = wins / total_trades * 100 if total_trades > 0 else 0

        avg_win = df[df['pnl_points'] > 0]['pnl_percent'].mean() if wins > 0 else 0
        avg_loss = df[df['pnl_points'] <= 0]['pnl_percent'].mean() if losses > 0 else 0

        total_return = df['pnl_percent'].sum()
        max_drawdown = self._calculate_max_drawdown(df)

        print("\n" + "="*60)
        print("BACKTEST RESULTS")
        print("="*60)
        print(f"Total Trades:        {total_trades}")
        print(f"Wins:                {wins}")
        print(f"Losses:              {losses}")
        print(f"Win Rate:            {win_rate:.2f}%")
        print(f"Average Win:         {avg_win:.2f}%")
        print(f"Average Loss:        {avg_loss:.2f}%")
        print(f"Total Return:       {total_return:.2f}%")
        print(f"Max Drawdown:        {max_drawdown:.2f}%")
        print(f"Profit Factor:       {abs(avg_win/avg_loss) if avg_loss != 0 else 0:.2f}")
        print("="*60)

        return df

    def _calculate_max_drawdown(self, df: pd.DataFrame) -> float:
        """Calculate maximum drawdown"""
        cumulative = (1 + df['pnl_percent']/100).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        return abs(drawdown.min()) if len(drawdown) > 0 else 0


# ============================================================================
# DATA DOWNLOADER (FOR MT5/OTHER SOURCES)
# ============================================================================

class DataDownloader:
    """
    Downloads historical data for backtesting.
    Supports multiple data sources.
    """

    @staticmethod
    def load_csv(filepath: str, timeframe: str = "H1") -> pd.DataFrame:
        """Load data from CSV file"""
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        df.set_index('timestamp', inplace=True)
        return df

    @staticmethod
    def generate_synthetic_data(start_date: str, end_date: str,
                                timeframe_minutes: int = 60,
                                initial_price: float = 1800.0) -> pd.DataFrame:
        """
        Generate synthetic XAU/USD data for testing.
        Based on realistic volatility characteristics of gold.
        """
        dates = pd.date_range(start=start_date, end=end_date, freq=f'{timeframe_minutes}min')

        np.random.seed(42)  # Reproducible results

        n = len(dates)
        returns = np.random.normal(0.0001, 0.005, n)  # Mean return, volatility

        # Add trends and volatility clusters
        for i in range(100, n):
            if abs(returns[i-1]) > 0.01:
                returns[i] *= 1.5  # Volatility clustering

        prices = [initial_price]
        for r in returns[1:]:
            prices.append(prices[-1] * (1 + r))

        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            volatility = 5 + np.random.uniform(-2, 2)  # Variable spread
            open_price = close * (1 + np.random.normal(0, 0.001))
            high = max(open_price, close) + np.random.uniform(0, volatility)
            low = min(open_price, close) - np.random.uniform(0, volatility)
            volume = np.random.randint(1000, 10000)

            data.append({
                'timestamp': date,
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)

        return df

    @staticmethod
    def resample_to_m5(df: pd.DataFrame) -> pd.DataFrame:
        """Resample H1 data to M5"""
        m5 = df.resample('5min').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        return m5.dropna()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main backtesting execution"""
    # Configuration
    config = BacktestConfig(
        symbol="XAUUSD",
        start_date="2021-01-01",
        end_date="2026-01-01",
        initial_capital=10000.0,
        risk_per_trade=1.0,
        snr_min_retests=2,
        risk_reward_target=2.0
    )

    print("XAU/USD Backtesting System")
    print("="*50)

    # Generate/Load data
    print("\nGenerating synthetic data for 5 years...")
    h1_data = DataDownloader.generate_synthetic_data(
        start_date=config.start_date,
        end_date=config.end_date,
        timeframe_minutes=60,
        initial_price=1800.0
    )

    print(f"H1 data generated: {len(h1_data)} candles")

    # Resample to M5
    m5_data = DataDownloader.resample_to_m5(h1_data)
    print(f"M5 data generated: {len(m5_data)} candles")

    # Run backtest
    print("\nRunning backtest...")
    backtester = MultiTimeframeBacktester(config)
    results = backtester.run(h1_data, m5_data)

    # Save results
    if len(results) > 0:
        results.to_csv('backtest_results.csv', index=False)
        print("\nResults saved to backtest_results.csv")

        # Detailed analysis
        print("\n" + "="*50)
        print("EXIT REASON BREAKDOWN")
        print("="*50)
        exit_summary = results.groupby('exit_reason').agg({
            'pnl_percent': ['count', 'mean', 'sum']
        }).round(2)
        print(exit_summary)

        print("\n" + "="*50)
        print("DIRECTION BREAKDOWN")
        print("="*50)
        direction_summary = results.groupby('direction').agg({
            'pnl_percent': ['count', 'mean', 'sum']
        }).round(2)
        print(direction_summary)


if __name__ == "__main__":
    main()