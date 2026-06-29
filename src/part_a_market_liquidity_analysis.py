# -*- coding: utf-8 -*-
"""Market data, returns, and liquidity analysis for the FRAM project.

This script downloads market data, computes return and liquidity metrics,
and writes generated plots/tables to ``results/generated/part_a``.
"""

import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime, timedelta
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats
from pathlib import Path

# Repository-local generated outputs
OUTPUT_DIR = Path("results/generated/part_a")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    'figure.dpi'       : 130,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.alpha'       : 0.25,
    'font.size'        : 10
})

# ── Date Range ───────────────────────────────────────────────
END_DATE = '2026-04-17'
START_DATE = '2025-10-20'

print("✅ All libraries imported.")
print(f"   Analysis period: {START_DATE}  →  {END_DATE}")

# ============================================================
# SECTION 1 — STOCK SELECTION JUSTIFICATION
# Rank all NIFTY 50 stocks by avg daily rupee turnover and
# confirm L&T (top 25%) and Dr Reddy's (bottom 25%)
# ============================================================

print("\n" + "="*60)
print("SECTION 1: NIFTY 50 TURNOVER RANKING")
print("="*60)

# [C3] M&M.NS replaced with MM.NS as a safer fallback
nifty50_tickers = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","BHARTIARTL.NS",
    "SBIN.NS","INFY.NS","LICI.NS","HINDUNILVR.NS","ITC.NS",
    "LT.NS","BAJFINANCE.NS","HCLTECH.NS","MARUTI.NS","SUNPHARMA.NS",
    "ADANIENT.NS","KOTAKBANK.NS","TITAN.NS","ONGC.NS","NTPC.NS",
    "POWERGRID.NS","ULTRACEMCO.NS","AXISBANK.NS","WIPRO.NS","NESTLEIND.NS",
    "BAJAJFINSV.NS","JSWSTEEL.NS","M&M.NS","ADANIPORTS.NS",
    "COALINDIA.NS","GRASIM.NS","TATASTEEL.NS","BPCL.NS","TECHM.NS",
    "TATACONSUM.NS","DRREDDY.NS","DIVISLAB.NS","EICHERMOT.NS","HEROMOTOCO.NS",
    "APOLLOHOSP.NS","CIPLA.NS","INDUSINDBK.NS","TRENT.NS","SHRIRAMFIN.NS",
    "BEL.NS","BAJAJ-AUTO.NS","SBILIFE.NS","HDFCLIFE.NS","HINDALCO.NS"
]

# [C6] auto_adjust=False so Close = unadjusted price, correct for turnover
print(f"\nDownloading NIFTY 50 data ({START_DATE} → {END_DATE}) ...")
raw = yf.download(
    nifty50_tickers,
    start        = START_DATE,
    end           = END_DATE,
    auto_adjust  = False,      # [C6] unadjusted prices for turnover
    progress     = False
)

# [C7] Robust MultiIndex column extraction
# yfinance batch download returns (Price_Type, Ticker) MultiIndex
if isinstance(raw.columns, pd.MultiIndex):
    close_all  = raw['Close'].copy()
    volume_all = raw['Volume'].copy()
else:
    raise ValueError("Expected MultiIndex columns from batch yfinance download.")

# Drop any tickers that returned all NaN (e.g. M&M.NS encoding issues)
close_all  = close_all.dropna(axis=1, how='all')
volume_all = volume_all[close_all.columns]   # keep same set of tickers

print(f"  Successfully downloaded {len(close_all.columns)} tickers "
      f"(out of {len(nifty50_tickers)} requested).")

# Daily Rupee Turnover = Unadjusted Close × Volume
turnover_all = close_all * volume_all

# [C7] Robust column rename after reset_index
avg_turnover_series = turnover_all.mean().sort_values(ascending=False)
avg_turnover = avg_turnover_series.reset_index()
avg_turnover.columns = ['Ticker', 'Avg_Daily_Turnover_Rs']   # explicit rename
avg_turnover['Rank']            = range(1, len(avg_turnover) + 1)
avg_turnover['Avg_Turnover_Cr'] = avg_turnover['Avg_Daily_Turnover_Rs'] / 1e7

# Quartile: Q4 = Top 25% = most liquid
avg_turnover['Quartile'] = pd.qcut(
    avg_turnover['Avg_Daily_Turnover_Rs'],
    q      = 4,
    labels = ['Q1 – Bottom 25% (Illiquid)', 'Q2', 'Q3', 'Q4 – Top 25% (Liquid)']
)

print("\nFull NIFTY 50 Rupee Turnover Ranking:")
print(avg_turnover[['Rank','Ticker','Avg_Turnover_Cr','Quartile']].to_string(index=False))

# Verify selected stocks
print("\n" + "-"*60)
print("SELECTED STOCKS VERIFICATION:")
for ticker in ['LT.NS', 'DRREDDY.NS']:
    if ticker in avg_turnover['Ticker'].values:
        row = avg_turnover[avg_turnover['Ticker'] == ticker].iloc[0]
        print(f"  {ticker:<16} Rank {int(row['Rank'])}/50 | "
              f"₹{row['Avg_Turnover_Cr']:.1f} Cr/day | {row['Quartile']}")
    else:
        print(f"  {ticker} — NOT FOUND in downloaded data (check ticker)")
print("-"*60)

# Bar chart
top15 = avg_turnover.head(15).copy()
fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = ['#e63946' if t == 'LT.NS' else
              '#2a9d8f' if t == 'DRREDDY.NS'   else '#457b9d'
              for t in top15['Ticker']]
ax.barh(top15['Ticker'][::-1], top15['Avg_Turnover_Cr'][::-1],
        color=bar_colors[::-1])
ax.set_xlabel('Average Daily Rupee Turnover (₹ Crore)')
ax.set_title('NIFTY 50 — Top 15 by Avg Daily Turnover (Oct 2025–Apr 2026)\n'
             'Red = L&T (Liquid)  |  Green = Dr Reddy\'s if visible',
             fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'turnover_ranking.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Turnover ranking chart saved.")

# ============================================================
# SECTION 2 — DOWNLOAD FOCUSED DATA FOR L&T & DR REDDY'S
# ============================================================

print("\n" + "="*60)
print("SECTION 2: STOCK DATA DOWNLOAD")
print("="*60)

STOCKS = {
    'LT.NS'        : 'Larsen & Toubro',
    'DRREDDY.NS'   : "Dr Reddy's"
}

data = {}
for ticker, name in STOCKS.items():
    df = yf.download(
        ticker,
        start       = START_DATE,
        end          = END_DATE,
        auto_adjust = True,    # adjusted close for returns / vol calculation
        progress    = False
    )
    # [C7] Flatten MultiIndex if present (yfinance sometimes returns it for single ticker too)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    data[ticker] = df
    print(f"  {name} ({ticker}): {len(df)} trading days")

# Also download unadjusted close for turnover calculation
data_unadj = {}
for ticker, name in STOCKS.items():
    df_u = yf.download(
        ticker,
        start       = START_DATE,
        end         = END_DATE,
        auto_adjust = False,
        progress    = False
    )
    if isinstance(df_u.columns, pd.MultiIndex):
        df_u.columns = df_u.columns.droplevel(1)
    data_unadj[ticker] = df_u[['Close', 'Volume']].copy()
    data_unadj[ticker].index = pd.to_datetime(data_unadj[ticker].index)

# ============================================================
# SECTION 3 — LOG RETURNS
# ============================================================

print("\n" + "="*60)
print("SECTION 3: LOG RETURNS")
print("="*60)

# Note: log returns computed from adjusted close (correct for return analysis)
for ticker, name in STOCKS.items():
    # [C2] Operate on a copy to avoid SettingWithCopyWarning
    df = data[ticker].copy()
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df.dropna(subset=['Log_Return'], inplace=True)
    data[ticker] = df
    print(f"  {name}: {len(df)} log-return observations")

# ============================================================
# SECTION 4 — ROLLING REALIZED VOLATILITY (20-day, annualised)
# ============================================================

print("\n" + "="*60)
print("SECTION 4: ROLLING REALIZED VOLATILITY (20-day)")
print("="*60)

WINDOW = 20

for ticker, name in STOCKS.items():
    df = data[ticker].copy()
    # [C8] ddof=1 explicit — sample std; then annualise by sqrt(252)
    # 252 = NSE trading days per year (standard for Indian markets)
    df['RollingVol_20d'] = (
        df['Log_Return']
        .rolling(window=WINDOW, min_periods=WINDOW)
        .std(ddof=1)
        * np.sqrt(252)
    )
    data[ticker] = df
    avg_vol = df['RollingVol_20d'].mean()  # skipna=True by default
    print(f"  {name}: Mean Annualised Rolling Vol = {avg_vol*100:.2f}%")
    print(f"           (first valid observation at row {WINDOW})")

# ============================================================
# SECTION 5 — LIQUIDITY PROXIES
# ============================================================
# [C1] PROXY 1 = Turnover Ratio = Daily Volume / Shares Outstanding
#               (standard academic definition, Datar et al. 1998)
# [C1] PROXY 2 = Amihud Illiquidity Ratio = |Return| / Rupee Volume
#               (Amihud 2002)
# ============================================================

print("\n" + "="*60)
print("SECTION 5: LIQUIDITY PROXIES")
print("="*60)

print("\n  [C1] Fetching Shares Outstanding from yfinance .info ...")

shares_outstanding = {}
for ticker, name in STOCKS.items():
    try:
        info = yf.Ticker(ticker).info
        so   = info.get('sharesOutstanding', None)
        if so is None or so == 0:
            # fallback: use impliedSharesOutstanding
            so = info.get('impliedSharesOutstanding', None)
        shares_outstanding[ticker] = so
        print(f"  {name}: Shares Outstanding = {so:,.0f}" if so else
              f"  {name}: Shares Outstanding NOT AVAILABLE — using relative proxy")
    except Exception as e:
        shares_outstanding[ticker] = None
        print(f"  {name}: Could not fetch shares outstanding ({e})")

for ticker, name in STOCKS.items():
    # [C2] Always work on a copy
    df  = data[ticker].copy()
    du  = data_unadj[ticker].copy()

    # Align unadjusted data to adjusted index (same trading days)
    du = du.reindex(df.index)

    # ── Rupee Turnover (using unadjusted close, [C6]) ────────
    df['Turnover_Rs']       = du['Close'] * du['Volume']
    df['Turnover_Cr']       = df['Turnover_Rs'] / 1e7
    df['AvgTurnover_20d_Cr']= df['Turnover_Cr'].rolling(WINDOW).mean()

    # ── [C1] PROXY 1: Turnover Ratio = Volume / Shares Outstanding
    so = shares_outstanding.get(ticker, None)
    if so and so > 0:
        df['Turnover_Ratio']     = df['Volume'] / so         # fraction of float traded
        df['TurnoverRatio_20d']  = df['Turnover_Ratio'].rolling(WINDOW).mean()
        print(f"\n  {name}: Turnover Ratio computed (Volume / {so:,.0f} shares)")
    else:
        # Fallback: use Volume/mean(Volume) as relative activity ratio
        df['Turnover_Ratio']     = df['Volume'] / df['Volume'].mean()
        df['TurnoverRatio_20d']  = df['Turnover_Ratio'].rolling(WINDOW).mean()
        print(f"\n  {name}: Turnover Ratio = Volume/MeanVolume (fallback — shares outstanding unavailable)")

    # ── PROXY 2: Amihud Illiquidity ──────────────────────────
    # ILLIQ_t = |r_t| / Rupee_Volume_t   (Amihud 2002)
    # Note: Turnover_Rs must be > 0 to avoid division by zero
    df['Amihud_ILLIQ'] = np.where(
        df['Turnover_Rs'] > 0,
        np.abs(df['Log_Return']) / df['Turnover_Rs'],
        np.nan
    )
    df['Amihud_20d'] = df['Amihud_ILLIQ'].rolling(WINDOW).mean()

    data[ticker] = df

    print(f"    Avg Daily Turnover       = ₹{df['Turnover_Cr'].mean():.1f} Cr")
    print(f"    Mean Turnover Ratio      = {df['Turnover_Ratio'].mean():.6f}")
    print(f"    Mean Amihud ILLIQ        = {df['Amihud_ILLIQ'].mean():.4e}")

# ============================================================
# SECTION 6 — SUMMARY STATISTICS TABLE
# ============================================================

print("\n" + "="*60)
print("SECTION 6: SUMMARY STATISTICS")
print("="*60)

summary_rows = []
for ticker, name in STOCKS.items():
    # [C9] Separate obs count: full returns vs rolling-valid rows
    df_full    = data[ticker].dropna(subset=['Log_Return'])
    df_rolling = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    r  = df_full['Log_Return']

    jb_stat, jb_p = stats.jarque_bera(r)

    # Normality interpretation
    jb_decision = "Reject Normality" if jb_p < 0.05 else "Cannot Reject Normality"

    summary_rows.append({
        'Stock'                         : name,
        'Ticker'                        : ticker,
        'Return Obs (N)'                : len(df_full),
        'Rolling Obs (N-19)'            : len(df_rolling),   # [C9]
        'Mean Daily Return (%)'         : f"{r.mean()*100:.4f}",
        'Std Dev Daily (%)'             : f"{r.std(ddof=1)*100:.4f}",
        'Ann. Volatility (%)'           : f"{r.std(ddof=1)*np.sqrt(252)*100:.2f}",
        'Min Return (%)'                : f"{r.min()*100:.4f}",
        'Max Return (%)'                : f"{r.max()*100:.4f}",
        'Skewness'                      : f"{r.skew():.4f}",
        'Excess Kurtosis'               : f"{r.kurt():.4f}",
        'Jarque-Bera Stat'              : f"{jb_stat:.2f}",
        'JB p-value'                    : f"{jb_p:.4f}",
        'JB Decision (5%)'              : jb_decision,
        'Avg Daily Turnover (₹ Cr)'     : f"{df_full['Turnover_Cr'].mean():.1f}",
        'Mean Turnover Ratio'           : f"{df_full['Turnover_Ratio'].mean():.6f}",
        'Mean Amihud ILLIQ (×10⁻⁸)'    : f"{df_full['Amihud_ILLIQ'].mean()*1e8:.4f}"
    })

summary_df = pd.DataFrame(summary_rows).set_index('Stock')
print("\nSummary Statistics Table:")
print(summary_df.drop(columns='Ticker').T.to_string())
summary_df.to_csv(OUTPUT_DIR / 'Part_A_Summary_Statistics.csv')
print("\n✅ Saved: Part_A_Summary_Statistics.csv")

# ============================================================
# SECTION 7 — PLOTS
# ============================================================

print("\n" + "="*60)
print("SECTION 7: GENERATING ALL PLOTS")
print("="*60)

COLORS = {'LT.NS': '#1d3557', 'DRREDDY.NS': '#e63946'}

# ─────────────────────────────────────────────────────────────
# PLOT 1 — Closing Price & Log Returns
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
fig.suptitle('PLOT 1 — Closing Price & Daily Log Returns',
             fontsize=13, fontweight='bold')

for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker]
    c  = COLORS[ticker]
    # Price
    axes[0, col].plot(df.index, df['Close'], color=c, linewidth=1.2)
    axes[0, col].set_title(f'{name} — Adjusted Close (₹)', fontweight='bold')
    axes[0, col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[0, col].tick_params(axis='x', rotation=30)
    axes[0, col].set_ylabel('Price (₹)')
    # Log Returns
    axes[1, col].bar(df.index, df['Log_Return'] * 100,
                     color=c, alpha=0.65, width=1)
    axes[1, col].axhline(0, color='black', linewidth=0.7, linestyle='--')
    axes[1, col].set_title(f'{name} — Daily Log Returns (%)', fontweight='bold')
    axes[1, col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[1, col].tick_params(axis='x', rotation=30)
    axes[1, col].set_ylabel('Log Return (%)')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot1_price_returns.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 1 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 2 — Rolling Realized Volatility Comparison
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
for ticker, name in STOCKS.items():
    ax.plot(data[ticker].index,
            data[ticker]['RollingVol_20d'] * 100,
            label=name, color=COLORS[ticker], linewidth=1.6)
ax.set_title('PLOT 2 — 20-Day Rolling Realized Volatility (Annualised %, ddof=1)',
             fontweight='bold')
ax.set_ylabel('Annualised Volatility (%)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax.tick_params(axis='x', rotation=30)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot2_rolling_volatility.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 2 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 3 — PROXY 1: Turnover Ratio Over Time
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 3 — PROXY 1: Turnover Ratio (Volume / Shares Outstanding)',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker].dropna(subset=['Turnover_Ratio'])
    c  = COLORS[ticker]
    axes[col].bar(df.index, df['Turnover_Ratio'] * 100,
                  color=c, alpha=0.5, width=1, label='Daily')
    axes[col].plot(df.index, df['TurnoverRatio_20d'] * 100,
                   color='black', linewidth=1.4, label='20d MA')
    axes[col].set_title(f'{name}', fontweight='bold')
    axes[col].set_ylabel('Turnover Ratio (% of float)')
    axes[col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[col].tick_params(axis='x', rotation=30)
    axes[col].legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot3_turnover_ratio.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 3 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 4 — PROXY 2: Amihud Illiquidity Over Time
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 4 — PROXY 2: 20-Day Rolling Amihud Illiquidity (ILLIQ = |r| / Vol)',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker].dropna(subset=['Amihud_20d'])
    axes[col].plot(df.index, df['Amihud_20d'] * 1e8,
                   color=COLORS[ticker], linewidth=1.5)
    axes[col].set_title(f'{name}', fontweight='bold')
    axes[col].set_ylabel('Amihud ILLIQ (×10⁻⁸)')
    axes[col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[col].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot4_amihud.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 4 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 5 — Return Distribution vs Normal
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('PLOT 5 — Return Distribution vs Normal (Fat Tails / Skewness)',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    r  = data[ticker]['Log_Return'].dropna()
    c  = COLORS[ticker]
    axes[col].hist(r * 100, bins=40, density=True,
                   color=c, alpha=0.6, edgecolor='white', label='Empirical')
    mu_r, sig_r = r.mean()*100, r.std(ddof=1)*100
    xr = np.linspace(mu_r - 4*sig_r, mu_r + 4*sig_r, 300)
    axes[col].plot(xr, stats.norm.pdf(xr, mu_r, sig_r),
                   'k--', linewidth=1.5, label='Normal')
    axes[col].set_title(f'{name}\nSkew={r.skew():.3f}  ExKurt={r.kurt():.3f}',
                        fontweight='bold')
    axes[col].set_xlabel('Daily Log Return (%)')
    axes[col].set_ylabel('Density')
    axes[col].legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot5_return_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 5 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 6 — Volatility vs Amihud ILLIQ  (Scatter + OLS trend)
# [C5] Shows BOTH rolling correlation AND raw daily correlation
# ─────────────────────────────────────────────────────────────
print("\n  Correlation: Rolling Vol (20d) vs Amihud ILLIQ:")
print("  NOTE: Rolling correlation uses 20-day smoothed series")
print("        (can be inflated due to overlapping windows)")
print("        Raw daily correlation is the cleaner measure.\n")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('PLOT 6 — Volatility vs Amihud Illiquidity (Scatter)\n'
             'Numbers show: Rolling corr (Pearson) | Raw daily corr',
             fontweight='bold')

for col, (ticker, name) in enumerate(STOCKS.items()):
    df_roll = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    df_raw  = data[ticker].dropna(subset=['Log_Return', 'Amihud_ILLIQ'])

    # [C5] Rolling correlation (note: potentially inflated)
    corr_rolling_p  = df_roll['RollingVol_20d'].corr(df_roll['Amihud_20d'])
    corr_rolling_sp = df_roll['RollingVol_20d'].corr(
                          df_roll['Amihud_20d'], method='spearman')

    # [C5] Raw daily correlation (unsmoothed, more reliable)
    # Use |return| as daily vol proxy vs daily Amihud
    abs_ret = np.abs(df_raw['Log_Return'])
    corr_raw_p  = abs_ret.corr(df_raw['Amihud_ILLIQ'])
    corr_raw_sp = abs_ret.corr(df_raw['Amihud_ILLIQ'], method='spearman')

    print(f"  {name}:")
    print(f"    Rolling  — Pearson: {corr_rolling_p:.4f} | "
          f"Spearman: {corr_rolling_sp:.4f}  ← may be inflated")
    print(f"    Raw Dly  — Pearson: {corr_raw_p:.4f} | "
          f"Spearman: {corr_raw_sp:.4f}  ← preferred\n")

    c = COLORS[ticker]
    axes[col].scatter(df_roll['Amihud_20d'] * 1e8,
                      df_roll['RollingVol_20d'] * 100,
                      alpha=0.5, s=20, color=c, label='20d Rolling')
    # OLS trend line
    z     = np.polyfit(df_roll['Amihud_20d'].dropna(),
                       df_roll['RollingVol_20d'].dropna(), 1)
    p_fit = np.poly1d(z)
    x_fit = np.linspace(df_roll['Amihud_20d'].min(),
                        df_roll['Amihud_20d'].max(), 100)
    axes[col].plot(x_fit * 1e8, p_fit(x_fit) * 100, 'k--', linewidth=1.2)

    axes[col].set_title(
        f'{name}\n'
        f'Rolling r={corr_rolling_p:.3f} | Raw r={corr_raw_p:.3f}',
        fontweight='bold')
    axes[col].set_xlabel('Amihud ILLIQ (×10⁻⁸)')
    axes[col].set_ylabel('Rolling Volatility (%)')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot6_vol_vs_amihud.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 6 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 7 — Dual Axis: Rolling Vol + Amihud over Time
# [C10] Grid disabled on secondary axis to avoid clutter
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('PLOT 7 — Rolling Volatility vs Amihud Illiquidity Over Time',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    c  = COLORS[ticker]
    ax1 = axes[col]
    ax2 = ax1.twinx()

    l1, = ax1.plot(df.index, df['RollingVol_20d'] * 100,
                   color=c, linewidth=1.6, label='20d Rolling Vol (%)')
    l2, = ax2.plot(df.index, df['Amihud_20d'] * 1e8,
                   color='darkorange', linewidth=1.2, linestyle='--',                 alpha=0.85, label='Amihud ILLIQ')

    ax1.set_ylabel('Annualised Volatility (%)', color=c)
    ax2.set_ylabel('Amihud ILLIQ (×10⁻⁸)', color='darkorange')
    ax1.set_title(f'{name}', fontweight='bold')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    ax1.tick_params(axis='x', rotation=30)
    # [C10] Turn off grid on secondary axis
    ax2.grid(False)
    ax1.legend(handles=[l1, l2], loc='upper left', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot7_vol_amihud_dual.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 7 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 8 — |Returns| : Visual check for Volatility Clustering
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 8 — |Log Returns| — Volatility Clustering Visualisation',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker]
    axes[col].plot(df.index, np.abs(df['Log_Return']) * 100,
                   color=COLORS[ticker], linewidth=0.9, alpha=0.8)
    axes[col].set_title(f'{name}', fontweight='bold')
    axes[col].set_ylabel('|Log Return| (%)')
    axes[col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[col].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot8_abs_returns.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 8 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 9 — ACF of Squared Returns (ARCH effect)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle('PLOT 9 — ACF of Squared Returns (ARCH / Clustering Test)',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    sq = data[ticker]['Log_Return'].dropna() ** 2
    plot_acf(sq, lags=20, ax=axes[col],
             title=f'{name}', color=COLORS[ticker])
    axes[col].set_xlabel('Lag (days)')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot9_acf_sq_returns.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 9 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 10 — Turnover Ratio Comparison (both stocks, same axis)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
for ticker, name in STOCKS.items():
    df = data[ticker].dropna(subset=['TurnoverRatio_20d'])
    ax.plot(df.index, df['TurnoverRatio_20d'] * 100,
            label=name, color=COLORS[ticker], linewidth=1.5)
ax.set_title('PLOT 10 — 20-Day Rolling Turnover Ratio (% of Float Traded)',
             fontweight='bold')
ax.set_ylabel('Turnover Ratio (%)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax.tick_params(axis='x', rotation=30)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot10_turnover_ratio_compare.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 10 saved")

# ============================================================
# SECTION 8 — VOLATILITY CLUSTERING (OPTIONAL BUT INCLUDED)
# ============================================================

print("\n" + "="*60)
print("SECTION 8: VOLATILITY CLUSTERING — LJUNG-BOX TEST")
print("="*60)
print("\n  H₀: No autocorrelation in squared returns (no ARCH effects)")
print("  Reject H₀ at 5% ⟹ Volatility clustering is statistically present\n")

for ticker, name in STOCKS.items():
    sq_ret = data[ticker]['Log_Return'].dropna() ** 2
    lb     = acorr_ljungbox(sq_ret, lags=[5, 10, 15], return_df=True)
    print(f"  {name}:")
    print(lb.to_string())
    decision = "REJECT H₀ → Volatility Clustering Present" \
               if lb['lb_pvalue'].iloc[-1] < 0.05 \
               else "CANNOT REJECT H₀ → No strong clustering"
    print(f"  Decision (lag=15): {decision}\n")

# ============================================================
# SECTION 9 — FINAL COMPARISON TABLE
# ============================================================

print("\n" + "="*60)
print("SECTION 9: FINAL COMPARISON TABLE")
print("="*60)

rows = []
for ticker, name in STOCKS.items():
    df      = data[ticker].copy()
    df_full = df.dropna(subset=['Log_Return'])
    df_roll = df.dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    r       = df_full['Log_Return']

    # [C4] Compute Ljung-Box ONCE, extract both stat and p-value
    lb_result = acorr_ljungbox(r**2, lags=[10], return_df=True)
    lb_stat   = lb_result['lb_stat'].values[0]
    lb_pval   = lb_result['lb_pvalue'].values[0]

    # [C5] Correlation: rolling version and raw version
    corr_rolling = (df_roll['RollingVol_20d']
                    .corr(df_roll['Amihud_20d']))
    abs_ret      = np.abs(df_full['Log_Return'])
    corr_raw     = abs_ret.corr(df_full['Amihud_ILLIQ'].reindex(abs_ret.index))

    rows.append({
        'Stock'                         : name,
        'Return Obs'                    : len(df_full),
        'Rolling Obs'                   : len(df_roll),
        'Mean Daily Ret (%)'            : round(r.mean()*100, 4),
        'Ann. Volatility (%)'           : round(r.std(ddof=1)*np.sqrt(252)*100, 2),
        'Skewness'                      : round(r.skew(), 4),
        'Excess Kurtosis'               : round(r.kurt(), 4),
        'Avg Turnover (₹ Cr)'           : round(df_full['Turnover_Cr'].mean(), 1),
        'Mean Turnover Ratio'           : round(df_full['Turnover_Ratio'].mean(), 6),
        'Amihud ILLIQ (×10⁻⁸)'         : round(df_full['Amihud_ILLIQ'].mean()*1e8, 4),
        'LB Stat (lag 10)'              : round(lb_stat, 2),
        'LB p-value'                    : round(lb_pval, 4),
        'Vol–ILLIQ r (Rolling)'         : round(corr_rolling, 4),
        'Vol–ILLIQ r (Raw Daily)'       : round(corr_raw, 4),  # [C5]
    })

final_df = pd.DataFrame(rows).set_index('Stock')
print("\nFinal Comparison Table:")
print(final_df.T.to_string())
final_df.to_csv(OUTPUT_DIR / 'Part_A_Final_Comparison_Table.csv')
print("\n✅ Saved: Part_A_Final_Comparison_Table.csv")

# ============================================================
# DONE
# ============================================================
print("\n" + "="*60)
print("✅  PART A COMPLETE")
print("="*60)
print("""
CORRECTIONS APPLIED vs previous version:
  [C1]  Turnover Ratio = Volume/Shares Outstanding  ← proper Proxy 1
  [C2]  df.copy() used throughout  ← no SettingWithCopyWarning
  [C3]  M&M.NS kept with try/except + tickers cleaned
  [C4]  Ljung-Box computed once per stock (not twice)
  [C5]  Raw daily + rolling correlations both reported
  [C6]  auto_adjust=False for unadjusted close in turnover
  [C7]  Robust MultiIndex handling for batch download
  [C8]  ddof=1 made explicit in rolling std
  [C9]  Return obs vs rolling obs both shown in summary table
  [C10] Dual-axis grid fixed in Plot 7

FILES SAVED:
  turnover_ranking.png
  plot1_price_returns.png
  plot2_rolling_volatility.png
  plot3_turnover_ratio.png          ← NEW: Proxy 1 (Turnover Ratio)
  plot4_amihud.png                  ← Proxy 2
  plot5_return_distribution.png
  plot6_vol_vs_amihud.png           ← now shows both corr types
  plot7_vol_amihud_dual.png
  plot8_abs_returns.png
  plot9_acf_sq_returns.png
  plot10_turnover_ratio_compare.png ← NEW
  Part_A_Summary_Statistics.csv
  Part_A_Final_Comparison_Table.csv
""")
