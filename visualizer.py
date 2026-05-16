"""
XAU/USD Backtest Visualizer
Provides detailed analysis and visualization of backtest results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


class BacktestVisualizer:
    """Visualize and analyze backtest results"""

    def __init__(self, results: pd.DataFrame, save_dir: str = "charts"):
        self.results = results
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)

    def generate_all_charts(self):
        """Generate all visualization charts"""
        print("Generating analysis charts...")

        self.plot_performance_summary()
        self.plot_trade_analysis()
        self.plot_monthly_returns()
        self.plot_win_loss_analysis()
        self.plot_confidence_analysis()

        print(f"Charts saved to: {self.save_dir}/")

    def plot_performance_summary(self):
        """Generate performance summary dashboard"""
        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

        # Key Metrics
        total_trades = len(self.results)
        wins = len(self.results[self.results['pnl_points'] > 0])
        losses = len(self.results[self.results['pnl_points'] <= 0])
        win_rate = wins / total_trades * 100 if total_trades > 0 else 0

        # Equity Curve (large)
        ax1 = fig.add_subplot(gs[0, :])
        cumulative = (1 + self.results['pnl_percent'] / 100).cumprod()
        ax1.plot(cumulative.values, color='#2E86AB', linewidth=2)
        ax1.fill_between(range(len(cumulative)), 1, cumulative.values,
                        where=cumulative.values >= 1, color='#4CAF50', alpha=0.3)
        ax1.fill_between(range(len(cumulative)), 1, cumulative.values,
                        where=cumulative.values < 1, color='#F44336', alpha=0.3)
        ax1.set_title('Equity Curve', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Cumulative Return')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=1, color='black', linestyle='--', alpha=0.5)

        # Win Rate Pie
        ax2 = fig.add_subplot(gs[1, 0])
        colors = ['#4CAF50', '#F44336']
        if wins > 0 and losses > 0:
            ax2.pie([wins, losses], labels=['Win', 'Loss'],
                   colors=colors, autopct='%1.1f%%', startangle=90)
            ax2.set_title('Win Rate', fontsize=12, fontweight='bold')

        # Monthly Return Heatmap
        ax3 = fig.add_subplot(gs[1, 1])
        self.results['month'] = pd.to_datetime(self.results['exit_time']).dt.to_period('M')
        monthly = self.results.groupby('month')['pnl_percent'].sum()
        ax3.bar(range(len(monthly)), monthly.values,
               color=['#4CAF50' if x > 0 else '#F44336' for x in monthly.values])
        ax3.set_title('Monthly Returns', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Month')
        ax3.grid(True, alpha=0.3, axis='y')

        # Drawdown
        ax4 = fig.add_subplot(gs[1, 2])
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        ax4.fill_between(range(len(drawdown)), 0, drawdown.values, color='#F44336', alpha=0.5)
        ax4.set_title('Drawdown', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Drawdown (%)')
        ax4.grid(True, alpha=0.3)

        # Trade Distribution
        ax5 = fig.add_subplot(gs[2, :])
        colors = ['#4CAF50' if x > 0 else '#F44336' for x in self.results['pnl_percent']]
        ax5.bar(range(len(self.results)), self.results['pnl_percent'], color=colors, alpha=0.7)
        ax5.set_title('Trade P&L Distribution', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Trade Number')
        ax5.set_ylabel('P&L (%)')
        ax5.grid(True, alpha=0.3, axis='y')
        ax5.axhline(y=0, color='black', linestyle='-', alpha=0.5)

        plt.savefig(self.save_dir / 'performance_summary.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_trade_analysis(self):
        """Detailed trade analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # P&L Distribution
        ax1 = axes[0, 0]
        ax1.hist(self.results['pnl_percent'], bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax1.axvline(x=self.results['pnl_percent'].mean(), color='green', linestyle='--', linewidth=2)
        ax1.set_title('P&L Distribution', fontsize=12, fontweight='bold')
        ax1.set_xlabel('P&L (%)')
        ax1.grid(True, alpha=0.3)

        # Trade Duration
        if 'exit_time' in self.results.columns and 'entry_time' in self.results.columns:
            self.results['duration_hours'] = (
                pd.to_datetime(self.results['exit_time']) -
                pd.to_datetime(self.results['entry_time'])
            ).dt.total_seconds() / 3600

            ax2 = axes[0, 1]
            ax2.hist(self.results['duration_hours'], bins=30, color='#E67E22', alpha=0.7, edgecolor='black')
            ax2.set_title('Trade Duration', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Duration (Hours)')
            ax2.grid(True, alpha=0.3)

        # Setup Quality vs P&L
        ax3 = axes[1, 0]
        if 'setup_quality' in self.results.columns:
            ax3.scatter(self.results['setup_quality'], self.results['pnl_percent'],
                       c=['green' if x > 0 else 'red' for x in self.results['pnl_percent']],
                       alpha=0.6)
            ax3.set_title('Setup Quality vs P&L', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Setup Quality Score')
            ax3.set_ylabel('P&L (%)')
            ax3.grid(True, alpha=0.3)

        # Exit Reason Breakdown
        ax4 = axes[1, 1]
        exit_counts = self.results['exit_reason'].value_counts()
        colors = {'take_profit': '#4CAF50', 'stop_loss': '#F44336', 'timeout': '#9E9E9E'}
        ax4.bar(exit_counts.index, exit_counts.values,
               color=[colors.get(x, '#2E86AB') for x in exit_counts.index])
        ax4.set_title('Exit Reason Breakdown', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Exit Reason')
        ax4.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.save_dir / 'trade_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_monthly_returns(self):
        """Monthly returns heatmap"""
        if 'exit_time' not in self.results.columns:
            return

        self.results['year_month'] = pd.to_datetime(self.results['exit_time']).dt.to_period('M')

        # Create pivot table for heatmap
        monthly = self.results.groupby('year_month')['pnl_percent'].agg(['sum', 'count', 'mean'])
        monthly.index = monthly.index.astype(str)

        # Plot
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))

        # Monthly P&L Bar
        ax1 = axes[0]
        bars = ax1.bar(range(len(monthly)), monthly['sum'].values,
                     color=['#4CAF50' if x > 0 else '#F44336' for x in monthly['sum'].values])
        ax1.set_title('Monthly P&L', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Month')
        ax1.set_ylabel('P&L (%)')

        # Add trade count labels
        for i, (bar, count) in enumerate(zip(bars, monthly['count'].values)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'n={int(count)}', ha='center', va='bottom', fontsize=8)

        ax1.grid(True, alpha=0.3, axis='y')
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)

        # Win Rate by Month
        ax2 = axes[1]
        self.results['is_win'] = self.results['pnl_points'] > 0
        monthly_wr = self.results.groupby('year_month')['is_win'].mean() * 100
        ax2.bar(range(len(monthly_wr)), monthly_wr.values, color='#2E86AB', alpha=0.7)
        ax2.axhline(y=50, color='red', linestyle='--', alpha=0.7)
        ax2.set_title('Monthly Win Rate', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Month')
        ax2.set_ylabel('Win Rate (%)')
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.save_dir / 'monthly_returns.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_win_loss_analysis(self):
        """Win/Loss detailed analysis"""
        wins = self.results[self.results['pnl_points'] > 0]
        losses = self.results[self.results['pnl_points'] <= 0]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Win vs Loss Count
        ax1 = axes[0]
        ax1.bar(['Wins', 'Losses'], [len(wins), len(losses)],
               color=['#4CAF50', '#F44336'], alpha=0.8)
        ax1.set_title('Win/Loss Count', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')

        # Average Win vs Loss Size
        ax2 = axes[1]
        ax2.bar(['Avg Win', 'Avg Loss'],
               [wins['pnl_percent'].mean(), abs(losses['pnl_percent'].mean())],
               color=['#4CAF50', '#F44336'], alpha=0.8)
        ax2.set_title('Average Win/Loss Size', fontsize=12, fontweight='bold')
        ax2.set_ylabel('P&L (%)')
        ax2.grid(True, alpha=0.3, axis='y')

        # Best/Worst Trades
        ax3 = axes[2]
        best = self.results['pnl_percent'].nlargest(5)
        worst = self.results['pnl_percent'].nsmallest(5)
        combined = pd.concat([best, worst])
        colors = ['#4CAF50' if x > 0 else '#F44336' for x in combined.values]
        ax3.barh(range(len(combined)), combined.values, color=colors, alpha=0.8)
        ax3.set_title('Best/Worst 5 Trades', fontsize=12, fontweight='bold')
        ax3.set_xlabel('P&L (%)')
        ax3.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig(self.save_dir / 'win_loss_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_confidence_analysis(self):
        """Analyze trades by confidence score"""
        if 'setup_quality' not in self.results.columns:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Confidence Distribution
        ax1 = axes[0]
        ax1.hist(self.results['setup_quality'], bins=20, color='#9C27B0', alpha=0.7, edgecolor='black')
        ax1.set_title('Setup Quality Distribution', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Quality Score')
        ax1.grid(True, alpha=0.3)

        # P&L by Confidence Bucket
        ax2 = axes[1]
        self.results['quality_bucket'] = pd.cut(self.results['setup_quality'],
                                               bins=[0, 0.4, 0.6, 0.8, 1.0],
                                               labels=['Low', 'Medium', 'High', 'Very High'])
        pnl_by_quality = self.results.groupby('quality_bucket')['pnl_percent'].mean()
        colors = ['#F44336', '#FF9800', '#4CAF50', '#2E86AB']
        ax2.bar(pnl_by_quality.index, pnl_by_quality.values, color=colors, alpha=0.8)
        ax2.set_title('Average P&L by Confidence', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Confidence Level')
        ax2.set_ylabel('Average P&L (%)')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)

        plt.tight_layout()
        plt.savefig(self.save_dir / 'confidence_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()


def generate_report(results_path: str):
    """Generate comprehensive report from results CSV"""
    print(f"\nLoading results from: {results_path}")
    results = pd.read_csv(results_path, parse_dates=['entry_time', 'exit_time'])

    print("\nGenerating visualizations...")
    visualizer = BacktestVisualizer(results)
    visualizer.generate_all_charts()

    # Print summary statistics
    print("\n" + "="*60)
    print("COMPREHENSIVE BACKTEST SUMMARY")
    print("="*60)

    total_trades = len(results)
    wins = len(results[results['pnl_points'] > 0])
    losses = total_trades - wins
    win_rate = wins / total_trades * 100 if total_trades > 0 else 0

    avg_win = results[results['pnl_points'] > 0]['pnl_percent'].mean()
    avg_loss = results[results['pnl_points'] <= 0]['pnl_percent'].mean()

    total_return = results['pnl_percent'].sum()
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-" * 45)
    print(f"{'Total Trades':<30} {total_trades:>15}")
    print(f"{'Winning Trades':<30} {wins:>15}")
    print(f"{'Losing Trades':<30} {losses:>15}")
    print(f"{'Win Rate':<30} {win_rate:>14.2f}%")
    print(f"{'Average Win':<30} {avg_win:>14.2f}%")
    print(f"{'Average Loss':<30} {avg_loss:>14.2f}%")
    print(f"{'Total Return':<30} {total_return:>14.2f}%")
    print(f"{'Profit Factor':<30} {profit_factor:>15.2f}")

    # Exit reason analysis
    print(f"\n{'Exit Reason Breakdown:':<30}")
    exit_counts = results['exit_reason'].value_counts()
    for reason, count in exit_counts.items():
        pct = count / total_trades * 100
        print(f"  {reason:<28} {count:>8} ({pct:>5.1f}%)")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        generate_report(sys.argv[1])
    else:
        print("Usage: python visualizer.py <results_csv_path>")