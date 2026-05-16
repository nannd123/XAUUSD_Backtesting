# XAU/USD Backtesting System

## Metodologi Trading

### 1. Identifikasi SNR di HTF (H1)
- Deteksi Support/Resistance menggunakan swing detection
- Level SNR minimal harus di-retest **2 kali**
- Validasi kekuatan SNR berdasarkan jumlah touch

### 2. Konfirmasi di TF Rendah (M5)
- Saat harga menyentuh area SNR H1, zoom ke M5
- Cari konfirmasi price action:
  - **Engulfing candle** (bullish/bearish)
  - **Break of structure** pada M5

### 3. Entry dengan Risk:Reward 1:2
- Tempatkan **limit order** di RBS/SBR M5
- **Stop Loss** di liquidity sebelumnya pada H1
- **Take Profit** sebelum area SNR kuat di H1

### 4. Liquidity Heatmap Confluence
- Gunakan volume profile untuk identifikasi liquidity zones
- Confluence dengan arah trend untuk probabilitas lebih tinggi

---

## Struktur Project

```
xauusd_backtest/
├── backtest_engine.py    # Core engine (SNR, Price Action, Trading)
├── run_backtest.py       # Runner script
├── visualizer.py         # Charts & analysis
├── requirements.txt      # Dependencies
├── config.json           # Configuration file
└── README.md
```

---

## Instalasi

```bash
pip install -r requirements.txt
```

---

## Penggunaan

### Run Backtest Sederhana

```python
from run_backtest import run_backtest

results = run_backtest(
    symbol="XAUUSD",
    start_date="2021-01-01",
    end_date="2026-01-01",
    initial_capital=10000.0,
    snr_min_retests=2,
    rr_target=2.0
)
```

### Custom Configuration

```python
from backtest_engine import BacktestConfig

config = BacktestConfig(
    symbol="XAUUSD",
    start_date="2021-01-01",
    end_date="2026-01-01",
    initial_capital=10000.0,
    risk_per_trade=1.0,
    snr_min_retests=2,              # Minimal retests untuk SNR valid
    snr_tolerance=0.0005,            # Tolerance 0.05%
    engulfing_min_size_ratio=1.5,   # Engulfing candle 1.5x previous
    risk_reward_target=2.0,
    max_spread_points=3.0
)
```

### Generate Visualizations

```bash
python visualizer.py results_XAUUSD_2021-01-01_2026-01-01.csv
```

---

## Parameter Utama

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `snr_min_retests` | 2 | Minimal retest untuk validasi SNR |
| `snr_tolerance` | 0.0005 | Tolerance SNR dalam % |
| `engulfing_min_size_ratio` | 1.5 | Ukuran engulfing candle minimal |
| `structure_break_threshold` | 0.0002 | Threshold break of structure |
| `risk_reward_target` | 2.0 | Target Risk:Reward |
| `max_spread_points` | 3.0 | Max spread untuk eksekusi valid |

---

## Output

- `backtest_results.csv` - Detail semua trade
- `charts/` - Visualisasi:
  - `performance_summary.png` - Dashboard performa
  - `trade_analysis.png` - Analisis detail trade
  - `monthly_returns.png` - Return bulanan
  - `win_loss_analysis.png` - Analisis win/loss
  - `confidence_analysis.png` - Analisis setup quality

---

## Catatan Penting

1. **Data**: Saat ini menggunakan synthetic data untuk demo. Untuk hasil real, gunakan data historis dari broker (MT4/MT5/TradingView).

2. **Multi-Timeframe**: Sistem menggunakan H1 untuk SNR/Trend dan M5 untuk konfirmasi entry.

3. **Limit Order**: Entry menggunakan limit order di RBS/SBR M5 untuk simulasi yang lebih akurat.

4. **Liquidity**: Liquidity heatmap digunakan untuk confluence, bukan sinyal entry utama.

---

## Rekomendasi Platform Backtest

Untuk pengalaman terbaik dengan metodologi ini:

1. **Backtrader** - Open source, fleksibel, mendukung multi-timeframe
2. **Vectorbt** - Super fast, berbasis pandas, bagus untuk optimization
3. **TradingView Pine Script** - Visual backtesting, community sharing
4. **MetaTrader 5** - Real broker data, EA support
5. **QuantConnect** - Cloud-based, multiple asset classes

Sistem ini dirancang untuk kompatibilitas dengan semua platform di atas.