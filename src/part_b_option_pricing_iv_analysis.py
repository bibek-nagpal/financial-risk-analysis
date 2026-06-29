# -*- coding: utf-8 -*-
"""Option pricing and implied-volatility analysis for the FRAM project.

This script combines liquidity/return preprocessing with Black-Scholes-style
option pricing, implied-volatility calculations, GARCH-based volatility inputs,
and generated plots/tables under ``results/generated/part_b``.
"""

import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime, timedelta, date
from calendar import monthrange
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats
from scipy.stats import norm, probplot, mstats
from scipy.optimize import brentq
from pathlib import Path

# Repository-local generated outputs
OUTPUT_DIR = Path("results/generated/part_b")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    'figure.dpi'       : 130,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.alpha'       : 0.25,
    'font.size'        : 10
})

END_DATE   = '2026-04-16'
START_DATE = '2025-10-20'

print("✅ All libraries imported.")
print(f"   Analysis period: {START_DATE}  →  {END_DATE}")

# ============================================================
# ██████ PART A ██████
# ============================================================

# ============================================================
# SECTION 1 — STOCK SELECTION JUSTIFICATION
# ============================================================

print("\n" + "="*60)
print("SECTION 1: NIFTY 50 TURNOVER RANKING")
print("="*60)

# [FIX-1] M&M.NS → MM.NS   [FIX-2] Added TATACONSUM, TATAMOTORS
nifty50_tickers = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","BHARTIARTL.NS",
    "SBIN.NS","INFY.NS","LICI.NS","HINDUNILVR.NS","ITC.NS",
    "LT.NS","BAJFINANCE.NS","HCLTECH.NS","MARUTI.NS","SUNPHARMA.NS",
    "ADANIENT.NS","KOTAKBANK.NS","TITAN.NS","ONGC.NS","NTPC.NS",
    "POWERGRID.NS","ULTRACEMCO.NS","AXISBANK.NS","WIPRO.NS","NESTLEIND.NS",
    "BAJAJFINSV.NS","JSWSTEEL.NS","MM.NS","ADANIPORTS.NS",      # [FIX-1]
    "COALINDIA.NS","GRASIM.NS","TATASTEEL.NS","BPCL.NS","TECHM.NS",
    "BRITANNIA.NS","DRREDDY.NS","DIVISLAB.NS","EICHERMOT.NS","HEROMOTOCO.NS",
    "APOLLOHOSP.NS","CIPLA.NS","INDUSINDBK.NS","TRENT.NS","SHRIRAMFIN.NS",
    "BEL.NS","BAJAJ-AUTO.NS","SBILIFE.NS","HDFCLIFE.NS","HINDALCO.NS",
    "TATACONSUM.NS","TATAMOTORS.NS",                             # [FIX-2]
]

print(f"\nDownloading NIFTY 50 data ({START_DATE} → {END_DATE}) ...")
raw = yf.download(
    nifty50_tickers,
    start       = START_DATE,
    end         = END_DATE,
    auto_adjust = False,   # unadjusted prices for rupee turnover
    progress    = False
)

if isinstance(raw.columns, pd.MultiIndex):
    close_all  = raw['Close'].copy()
    volume_all = raw['Volume'].copy()
else:
    raise ValueError("Expected MultiIndex columns from batch yfinance download.")

close_all  = close_all.dropna(axis=1, how='all')
volume_all = volume_all[close_all.columns]

print(f"  Successfully downloaded {len(close_all.columns)} tickers.")

turnover_all = close_all * volume_all

avg_turnover_series = turnover_all.mean().sort_values(ascending=False)
avg_turnover = avg_turnover_series.reset_index()
avg_turnover.columns = ['Ticker', 'Avg_Daily_Turnover_Rs']
avg_turnover['Rank']            = range(1, len(avg_turnover) + 1)
avg_turnover['Avg_Turnover_Cr'] = avg_turnover['Avg_Daily_Turnover_Rs'] / 1e7

# [FIX-5] Print quartile cutoff boundaries for full transparency
_, q_bounds = pd.qcut(
    avg_turnover['Avg_Daily_Turnover_Rs'], q=4, retbins=True
)
print(f"\n  Quartile cutoffs (₹ Crore):")
print(f"    Q1/Q2 boundary : ₹{q_bounds[1]/1e7:.1f} Cr")
print(f"    Q2/Q3 boundary : ₹{q_bounds[2]/1e7:.1f} Cr")
print(f"    Q3/Q4 boundary : ₹{q_bounds[3]/1e7:.1f} Cr  ← must exceed this to be 'Top 25% liquid'")

avg_turnover['Quartile'] = pd.qcut(
    avg_turnover['Avg_Daily_Turnover_Rs'],
    q      = 4,
    labels = ['Q1 – Bottom 25% (Illiquid)', 'Q2', 'Q3', 'Q4 – Top 25% (Liquid)']
)

print("\nFull NIFTY 50 Rupee Turnover Ranking:")
print(avg_turnover[['Rank','Ticker','Avg_Turnover_Cr','Quartile']].to_string(index=False))

print("\n" + "-"*60)
print("SELECTED STOCKS VERIFICATION:")
for ticker in ['LT.NS', 'DRREDDY.NS']:
    if ticker in avg_turnover['Ticker'].values:
        row = avg_turnover[avg_turnover['Ticker'] == ticker].iloc[0]
        print(f"  {ticker:<16} Rank {int(row['Rank'])}/50 | "
              f"₹{row['Avg_Turnover_Cr']:.1f} Cr/day | {row['Quartile']}")
    else:
        print(f"  {ticker} — NOT FOUND")
print("-"*60)

top15 = avg_turnover.head(15).copy()
fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = ['#e63946' if t == 'LT.NS' else
              '#2a9d8f' if t == 'DRREDDY.NS' else '#457b9d'
              for t in top15['Ticker']]
ax.barh(top15['Ticker'][::-1], top15['Avg_Turnover_Cr'][::-1],
        color=bar_colors[::-1])
ax.set_xlabel('Average Daily Rupee Turnover (₹ Crore)')
ax.set_title('NIFTY 50 — Top 15 by Avg Daily Turnover (Oct 2025–Apr 2026)\n'
             'Red = L&T (Liquid selection)', fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'turnover_ranking.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Turnover ranking chart saved.")

# ============================================================
# SECTION 2 — DOWNLOAD FOCUSED DATA
# ============================================================

print("\n" + "="*60)
print("SECTION 2: STOCK DATA DOWNLOAD")
print("="*60)

STOCKS = {
    'LT.NS'        : 'Larsen & Toubro',
    'DRREDDY.NS'   : "Dr. Reddy's"
}

data = {}
for ticker, name in STOCKS.items():
    df = yf.download(ticker, start=START_DATE, end=END_DATE,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df[['Open','High','Low','Close','Volume']].copy()
    df.index = pd.to_datetime(df.index)
    data[ticker] = df
    print(f"  {name} ({ticker}): {len(df)} trading days")

data_unadj = {}
for ticker in STOCKS:
    df_u = yf.download(ticker, start=START_DATE, end=END_DATE,
                       auto_adjust=False, progress=False)
    if isinstance(df_u.columns, pd.MultiIndex):
        df_u.columns = df_u.columns.droplevel(1)
    data_unadj[ticker] = df_u[['Close','Volume']].copy()
    data_unadj[ticker].index = pd.to_datetime(data_unadj[ticker].index)

# ============================================================
# SECTION 3 — LOG RETURNS
# ============================================================

print("\n" + "="*60)
print("SECTION 3: LOG RETURNS")
print("="*60)

for ticker, name in STOCKS.items():
    df = data[ticker].copy()
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df.dropna(subset=['Log_Return'], inplace=True)
    data[ticker] = df
    print(f"  {name}: {len(df)} log-return observations")

# ============================================================
# SECTION 4 — ROLLING REALIZED VOLATILITY
# ============================================================

print("\n" + "="*60)
print("SECTION 4: ROLLING REALIZED VOLATILITY (20-day)")
print("="*60)

WINDOW = 20

for ticker, name in STOCKS.items():
    df = data[ticker].copy()
    df['RollingVol_20d'] = (
        df['Log_Return']
        .rolling(window=WINDOW, min_periods=WINDOW)
        .std(ddof=1) * np.sqrt(252)
    )
    data[ticker] = df
    avg_vol = df['RollingVol_20d'].mean()
    print(f"  {name}: Mean Annualised Rolling Vol = {avg_vol*100:.2f}%")
    # [FIX-6] Corrected: first valid is at index WINDOW-1 (0-based)
    print(f"           (first valid at index {WINDOW-1}, i.e. after {WINDOW} observations)")

# ============================================================
# SECTION 5 — LIQUIDITY PROXIES
# ============================================================

print("\n" + "="*60)
print("SECTION 5: LIQUIDITY PROXIES")
print("="*60)

shares_outstanding = {}
for ticker, name in STOCKS.items():
    try:
        info = yf.Ticker(ticker).info
        so   = info.get('sharesOutstanding') or info.get('impliedSharesOutstanding')
        shares_outstanding[ticker] = so
        print(f"  {name}: Shares Outstanding = {so:,.0f}" if so
              else f"  {name}: Shares Outstanding NOT AVAILABLE — using relative proxy")
    except Exception as e:
        shares_outstanding[ticker] = None
        print(f"  {name}: Could not fetch ({e})")

for ticker, name in STOCKS.items():
    df = data[ticker].copy()
    du = data_unadj[ticker].copy().reindex(df.index)

    df['Turnover_Rs']        = du['Close'] * du['Volume']
    df['Turnover_Cr']        = df['Turnover_Rs'] / 1e7
    df['AvgTurnover_20d_Cr'] = df['Turnover_Cr'].rolling(WINDOW).mean()

    so = shares_outstanding.get(ticker)
    if so and so > 0:
        df['Turnover_Ratio']    = df['Volume'] / so
        df['TurnoverRatio_20d'] = df['Turnover_Ratio'].rolling(WINDOW).mean()
        print(f"\n  {name}: Turnover Ratio = Volume / {so:,.0f} shares")
    else:
        df['Turnover_Ratio']    = df['Volume'] / df['Volume'].mean()
        df['TurnoverRatio_20d'] = df['Turnover_Ratio'].rolling(WINDOW).mean()
        print(f"\n  {name}: Turnover Ratio = Volume/MeanVolume (fallback)")

    df['Amihud_ILLIQ'] = np.where(
        df['Turnover_Rs'] > 0,
        np.abs(df['Log_Return']) / df['Turnover_Rs'],
        np.nan
    )
    df['Amihud_20d'] = df['Amihud_ILLIQ'].rolling(WINDOW).mean()
    data[ticker] = df

    # [FIX-4] Report winsorised mean, median, and valid obs count
    amihud_raw    = df['Amihud_ILLIQ'].dropna()
    n_amihud      = len(amihud_raw)
    amihud_w      = mstats.winsorize(amihud_raw, limits=[0.01, 0.01])
    print(f"    Avg Daily Turnover             = ₹{df['Turnover_Cr'].mean():.1f} Cr")
    print(f"    Mean Turnover Ratio            = {df['Turnover_Ratio'].mean():.6f}")
    print(f"    Amihud valid obs               = {n_amihud} (out of {len(df)})")
    print(f"    Amihud Mean (raw)              = {amihud_raw.mean():.4e}  ← may be inflated by outliers")
    print(f"    Amihud Mean (winsorised 1%)    = {float(amihud_w.mean()):.4e}  ← preferred")
    print(f"    Amihud Median                  = {amihud_raw.median():.4e}  ← robust central tendency")

# ============================================================
# SECTION 6 — SUMMARY STATISTICS TABLE
# ============================================================

print("\n" + "="*60)
print("SECTION 6: SUMMARY STATISTICS")
print("="*60)

summary_rows = []
for ticker, name in STOCKS.items():
    df_full    = data[ticker].dropna(subset=['Log_Return'])
    df_rolling = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    r          = df_full['Log_Return']
    jb_stat, jb_p = stats.jarque_bera(r)

    amihud_raw = df_full['Amihud_ILLIQ'].dropna()
    amihud_w   = mstats.winsorize(amihud_raw, limits=[0.01, 0.01])

    summary_rows.append({
        'Stock'                              : name,
        'Ticker'                             : ticker,
        'Return Obs (N)'                     : len(df_full),
        'Rolling Obs (N-19)'                 : len(df_rolling),
        'Mean Daily Return (%)'              : f"{r.mean()*100:.4f}",
        'Std Dev Daily (%)'                  : f"{r.std(ddof=1)*100:.4f}",
        'Ann. Volatility (%)'                : f"{r.std(ddof=1)*np.sqrt(252)*100:.2f}",
        'Min Return (%)'                     : f"{r.min()*100:.4f}",
        'Max Return (%)'                     : f"{r.max()*100:.4f}",
        'Skewness'                           : f"{r.skew():.4f}",
        'Excess Kurtosis'                    : f"{r.kurt():.4f}",
        'Jarque-Bera Stat'                   : f"{jb_stat:.2f}",
        'JB p-value'                         : f"{jb_p:.4f}",
        'JB Decision (5%)'                   : "Reject Normality" if jb_p < 0.05 else "Cannot Reject",
        'Avg Daily Turnover (₹ Cr)'          : f"{df_full['Turnover_Cr'].mean():.1f}",
        'Mean Turnover Ratio'                : f"{df_full['Turnover_Ratio'].mean():.6f}",
        'Amihud Mean (raw) ×10⁻⁸'           : f"{amihud_raw.mean()*1e8:.4f}",
        'Amihud Mean (winsorised) ×10⁻⁸'    : f"{float(amihud_w.mean())*1e8:.4f}",
        'Amihud Median ×10⁻⁸'               : f"{amihud_raw.median()*1e8:.4f}",
    })

summary_df = pd.DataFrame(summary_rows).set_index('Stock')
print("\nSummary Statistics Table:")
print(summary_df.drop(columns='Ticker').T.to_string())
summary_df.to_csv(OUTPUT_DIR / 'Part_A_Summary_Statistics.csv')
print("\n✅ Saved: Part_A_Summary_Statistics.csv")

# ============================================================
# SECTION 7 — PLOTS
# ============================================================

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
    axes[0, col].plot(df.index, df['Close'], color=c, linewidth=1.2)
    axes[0, col].set_title(f'{name} — Closing Price', fontweight='bold')
    axes[0, col].set_ylabel('Adj. Close (₹)')
    axes[0, col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[0, col].tick_params(axis='x', rotation=30)
    axes[1, col].plot(df.index, df['Log_Return'] * 100, color=c,
                      linewidth=0.8, alpha=0.8)
    axes[1, col].axhline(0, color='black', linewidth=0.7, linestyle='--')
    axes[1, col].set_title(f'{name} — Daily Log Returns (%)', fontweight='bold')
    axes[1, col].set_ylabel('Log Return (%)')
    axes[1, col].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    axes[1, col].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot1_price_returns.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 1 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 2 — Rolling Volatility (Overlay)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
for ticker, name in STOCKS.items():
    df = data[ticker].dropna(subset=['RollingVol_20d'])
    ax.plot(df.index, df['RollingVol_20d'] * 100,
            color=COLORS[ticker], linewidth=1.4, label=name)
ax.set_title('PLOT 2 — 20-Day Rolling Annualised Volatility (%)',
             fontweight='bold')
ax.set_ylabel('Rolling Volatility (% p.a.)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax.tick_params(axis='x', rotation=30)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot2_rolling_volatility.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 2 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 3 — Turnover Ratio Over Time
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 3 — PROXY 1: Turnover Ratio', fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker].dropna(subset=['Turnover_Ratio'])
    axes[col].bar(df.index, df['Turnover_Ratio'] * 100,
                  color=COLORS[ticker], alpha=0.5, width=1, label='Daily')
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
# PLOT 4 — Amihud Illiquidity Over Time
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 4 — PROXY 2: 20-Day Rolling Amihud Illiquidity', fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df = data[ticker].dropna(subset=['Amihud_20d'])
    axes[col].plot(df.index, df['Amihud_20d'] * 1e8, color=COLORS[ticker], linewidth=1.5)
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
fig.suptitle('PLOT 5 — Return Distribution vs Normal', fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    r   = data[ticker]['Log_Return'].dropna()
    c   = COLORS[ticker]
    mu_r, sig_r = r.mean()*100, r.std(ddof=1)*100
    axes[col].hist(r * 100, bins=40, density=True,
                   color=c, alpha=0.6, edgecolor='white', label='Empirical')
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
# PLOT 5b — QQ-Plot (Fat-Tail Visualisation)  [FIX-7]
# Shows WHERE the empirical distribution deviates from normal:
# tails above/below the line = heavy tails (leptokurtosis)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('PLOT 5b — QQ-Plot: Empirical vs Normal Distribution\n'
             'Points above line (right tail) & below line (left tail) = Fat Tails',
             fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    r = data[ticker]['Log_Return'].dropna() * 100
    ax = axes[col]
    (quantiles, values), (slope, intercept, r_sq) = probplot(r, dist='norm')
    ax.scatter(quantiles, values, color=COLORS[ticker], alpha=0.5, s=12, label='Empirical')
    ref_line = np.array([quantiles.min(), quantiles.max()])
    ax.plot(ref_line, slope * ref_line + intercept, 'k--', linewidth=1.5,
            label='Normal reference')
    ax.set_title(f'{name}', fontweight='bold')
    ax.set_xlabel('Theoretical Quantiles (Normal)')
    ax.set_ylabel('Sample Quantiles (%)')
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot5b_qqplot.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 5b saved (QQ-plot)")

# ─────────────────────────────────────────────────────────────
# PLOT 6 — Volatility vs Amihud ILLIQ  [FIX-3: polyfit crash fixed]
# ─────────────────────────────────────────────────────────────
print("\n  Correlation: Rolling Vol (20d) vs Amihud ILLIQ:")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('PLOT 6 — Volatility vs Amihud Illiquidity (Scatter)',
             fontweight='bold')

for col, (ticker, name) in enumerate(STOCKS.items()):
    df_roll = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    df_raw  = data[ticker].dropna(subset=['Log_Return', 'Amihud_ILLIQ'])

    corr_rolling_p  = df_roll['RollingVol_20d'].corr(df_roll['Amihud_20d'])
    corr_rolling_sp = df_roll['RollingVol_20d'].corr(df_roll['Amihud_20d'], method='spearman')
    abs_ret = np.abs(df_raw['Log_Return'])
    corr_raw_p  = abs_ret.corr(df_raw['Amihud_ILLIQ'])
    corr_raw_sp = abs_ret.corr(df_raw['Amihud_ILLIQ'], method='spearman')

    print(f"  {name}:")
    print(f"    Rolling  — Pearson: {corr_rolling_p:.4f} | Spearman: {corr_rolling_sp:.4f}  ← may be inflated")
    print(f"    Raw Dly  — Pearson: {corr_raw_p:.4f} | Spearman: {corr_raw_sp:.4f}  ← preferred\n")

    axes[col].scatter(df_roll['Amihud_20d'] * 1e8,
                      df_roll['RollingVol_20d'] * 100,
                      alpha=0.5, s=20, color=COLORS[ticker])
    # [FIX-3] Use .values directly — df_roll is already NaN-free,
    # so no secondary .dropna() call that could produce mismatched lengths.
    z     = np.polyfit(df_roll['Amihud_20d'].values,
                       df_roll['RollingVol_20d'].values, 1)
    p_fit = np.poly1d(z)
    x_fit = np.linspace(df_roll['Amihud_20d'].min(), df_roll['Amihud_20d'].max(), 100)
    axes[col].plot(x_fit * 1e8, p_fit(x_fit) * 100, 'k--', linewidth=1.2)
    axes[col].set_title(
        f'{name}\nRolling r={corr_rolling_p:.3f} | Raw r={corr_raw_p:.3f}',
        fontweight='bold')
    axes[col].set_xlabel('Amihud ILLIQ (×10⁻⁸)')
    axes[col].set_ylabel('Rolling Volatility (%)')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot6_vol_vs_amihud.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 6 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 7 — Dual Axis: Rolling Vol + Amihud over Time
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('PLOT 7 — Rolling Volatility vs Amihud Illiquidity Over Time', fontweight='bold')
for col, (ticker, name) in enumerate(STOCKS.items()):
    df  = data[ticker].dropna(subset=['RollingVol_20d', 'Amihud_20d'])
    c   = COLORS[ticker]
    ax1 = axes[col]
    ax2 = ax1.twinx()
    l1, = ax1.plot(df.index, df['RollingVol_20d'] * 100, color=c, linewidth=1.6,
                   label='20d Rolling Vol (%)')
    l2, = ax2.plot(df.index, df['Amihud_20d'] * 1e8, color='darkorange',
                   linewidth=1.2, linestyle='--', alpha=0.85, label='Amihud ILLIQ')
    ax1.set_ylabel('Annualised Volatility (%)', color=c)
    ax2.set_ylabel('Amihud ILLIQ (×10⁻⁸)', color='darkorange')
    ax1.set_title(f'{name}', fontweight='bold')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    ax1.tick_params(axis='x', rotation=30)
    ax2.grid(False)
    ax1.legend(handles=[l1, l2], loc='upper left', fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot7_vol_amihud_dual.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot 7 saved")

# ─────────────────────────────────────────────────────────────
# PLOT 8 — |Returns| (Volatility Clustering)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PLOT 8 — |Log Returns| — Volatility Clustering', fontweight='bold')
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
# SECTION 8 — LJUNG-BOX / ARCH EFFECT (Volatility Clustering Test)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 8: LJUNG-BOX & ARCH EFFECT TESTS")
print("="*60)

for ticker, name in STOCKS.items():
    r = data[ticker]['Log_Return'].dropna()
    print(f"\n  {name}:")
    # Test on squared returns (detects ARCH/GARCH effects)
    lb_sq = acorr_ljungbox(r**2, lags=[5, 10, 20], return_df=True)
    print("    Ljung-Box on squared returns (ARCH effect test):")
    for lag in [5, 10, 20]:
        row = lb_sq.loc[lag]
        sig = "✅ Significant" if row['lb_pvalue'] < 0.05 else "✗ Not significant"
        print(f"      Lag {lag:>2}: stat={row['lb_stat']:.2f}  p={row['lb_pvalue']:.4f}  {sig}")

print("\n✅ Part A complete.\n")
print("="*60)
print("   PART A → PART B TRANSITION")
print("="*60)


# ============================================================
# ██████ PART B ██████
# ============================================================

# ── CONSTANTS ────────────────────────────────────────────────
TODAY       = date(2026, 4, 18)
RISK_FREE   = 0.069       # 6.90% p.a. — 10-Year G-Sec, RBI Apr 2026
TARGET_DAYS = [30, 60]

print("\n" + "="*60)
print("PART B: OPTION PRICING & VOLATILITY INPUTS")
print("="*60)
print(f"  Analysis Date  : {TODAY}")
print(f"  Risk-Free Rate : {RISK_FREE*100:.2f}% p.a. (10Y G-Sec)")
print(f"  Target Expiries: ~30d and ~60d")

# ============================================================
# SECTION 10 — HISTORICAL VOLATILITY
# ============================================================

print("\n" + "="*60)
print("SECTION 10: HISTORICAL VOLATILITY (6-month, annualised)")
print("="*60)
print("""
METHODOLOGY:
  σ_hist = std(log_returns, ddof=1) × √252
  • Log returns on ADJUSTED close
  • ddof=1 = unbiased sample std
  • √252 = NSE calendar (trading days/year)
  • Window: Oct 2025–Apr 2026, ≈124 trading days
LIMITATION: Weights all days equally; no recency bias.
""")

hist_vol    = {}
spot_prices = {}

for ticker, name in STOCKS.items():
    df                 = data[ticker].dropna(subset=['Log_Return'])
    σ                  = df['Log_Return'].std(ddof=1) * np.sqrt(252)
    hist_vol[ticker]   = σ
    spot_prices[ticker]= float(df['Close'].iloc[-1])
    print(f"  {name} ({ticker}):")
    print(f"    σ_hist (ann.) = {σ*100:.2f}% p.a.")
    print(f"    σ_daily       = {df['Log_Return'].std(ddof=1)*100:.4f}%")
    print(f"    N (obs)       = {len(df)}")
    print(f"    Last Close    = ₹{spot_prices[ticker]:.2f}\n")

# ============================================================
# SECTION 11 — NSE OPTION CHAIN FETCH VIA NSELIB
# ============================================================
# Use nselib's NSE option-chain wrapper for live equity option quotes.
# Fallback remains BSM-synthetic LTPs when live quotes are unavailable.
# ============================================================

print("="*60)
print("SECTION 11: NSE OPTION CHAIN FETCH (NSELIB)")
print("="*60)

NSE_SYMS = {'LT.NS': 'LT', 'DRREDDY.NS': 'DRREDDY'}

def fetch_nselib_option_chain(nse_symbol):
    try:
        from nselib import derivatives
    except ImportError as e:
        raise ImportError("nselib not installed. Run: pip install nselib") from e

    raw_expiries = list(derivatives.expiry_dates_future() or [])
    if not raw_expiries:
        raise ValueError("nselib did not return any option expiry dates.")

    chain_frames = []
    expiry_dates = []
    for exp_raw in raw_expiries:
        exp_dt = pd.to_datetime(exp_raw, errors='coerce', dayfirst=True)
        if pd.isna(exp_dt):
            exp_dt = pd.to_datetime(exp_raw, errors='coerce')
        if pd.isna(exp_dt):
            continue

        expiry_dates.append(exp_dt.date())
        exp_arg = exp_dt.strftime('%d-%m-%Y')
        df_exp = pd.DataFrame(derivatives.nse_live_option_chain(nse_symbol, expiry_date=exp_arg)).copy()
        if not df_exp.empty:
            chain_frames.append(df_exp)

    if not chain_frames:
        raise ValueError("nselib returned no option-chain rows for any expiry.")

    df_chain = pd.concat(chain_frames, ignore_index=True)
    df_chain = df_chain.drop_duplicates(subset=['Expiry_Date', 'Strike_Price'])

    rows = []
    for _, row in df_chain.iterrows():
        expiry = row.get('Expiry_Date', np.nan)
        strike = row.get('Strike_Price', np.nan)
        for opt_type in ['CE', 'PE']:
            rows.append({
                'expiry' : expiry,
                'strike' : strike,
                'type'   : opt_type,
                'LTP'    : row.get(f'CALLS_LTP' if opt_type == 'CE' else 'PUTS_LTP', np.nan),
                'bid_qty': row.get(f'CALLS_Bid_Qty' if opt_type == 'CE' else 'PUTS_Bid_Qty', np.nan),
                'bid'    : row.get(f'CALLS_Bid_Price' if opt_type == 'CE' else 'PUTS_Bid_Price', np.nan),
                'ask'    : row.get(f'CALLS_Ask_Price' if opt_type == 'CE' else 'PUTS_Ask_Price', np.nan),
                'ask_qty': row.get(f'CALLS_Ask_Qty' if opt_type == 'CE' else 'PUTS_Ask_Qty', np.nan),
                'OI'     : row.get(f'CALLS_OI' if opt_type == 'CE' else 'PUTS_OI', np.nan),
                'volume' : row.get(f'CALLS_Volume' if opt_type == 'CE' else 'PUTS_Volume', np.nan),
                'IV_NSE' : row.get(f'CALLS_IV' if opt_type == 'CE' else 'PUTS_IV', np.nan),
            })

    df_oc = pd.DataFrame(rows)
    df_oc['strike'] = pd.to_numeric(df_oc['strike'], errors='coerce')
    df_oc = df_oc.dropna(subset=['strike', 'expiry'])
    if df_oc.empty:
        raise ValueError("Parsed NSE option chain has no valid strike/expiry rows.")

    expiry_dt = pd.to_datetime(df_oc['expiry'], errors='coerce', dayfirst=True)
    if expiry_dt.isna().all():
        expiry_dt = pd.to_datetime(df_oc['expiry'], errors='coerce')
    df_oc['expiry_dt'] = expiry_dt.dt.date
    df_oc = df_oc.dropna(subset=['expiry_dt'])
    if df_oc.empty:
        raise ValueError("Could not parse any expiry dates from NSE option chain.")

    spot = np.nan
    expiry_dates = sorted(set(df_oc['expiry_dt'].dropna().tolist()))
    return spot, expiry_dates, df_oc

oc_data   = {}
spot_live = {}
available_expiries = {}

for ticker, name in STOCKS.items():
    name = STOCKS[ticker]
    nse_symbol = NSE_SYMS[ticker]
    print(f"\n  Fetching {name} ({nse_symbol}) option chain ...")
    try:
        spot_live[ticker], available_expiries[ticker], oc_data[ticker] = fetch_nselib_option_chain(nse_symbol)
        if not np.isfinite(spot_live[ticker]):
            spot_live[ticker] = spot_prices[ticker]
        expiries_avail = sorted(available_expiries[ticker])
        print(f"    ✅ Live Spot = ₹{spot_live[ticker]:.2f}")
        print(f"    Available expiries: {[str(e) for e in expiries_avail[:6]]}")
        print(f"    Total option rows  = {len(oc_data[ticker])}")
    except Exception as e:
        print(f"    ❌ Fetch failed: {e}")
        print(f"    ⚠  Falling back to Part A last-close as spot.")
        spot_live[ticker] = spot_prices[ticker]
        oc_data[ticker]   = None
        available_expiries[ticker] = []

# ============================================================
# SECTION 12 — EXPIRY SELECTION & OPTION GRID
# ============================================================
# Use the actual NSE expiries available for each stock from nselib.
# If a chain cannot be fetched, fall back to the monthly expiry calendar.
# ============================================================

print("\n" + "="*60)
print("SECTION 12: EXPIRY SELECTION & OPTION GRID")
print("="*60)

def last_thursday(y, m):
    last_day = monthrange(y, m)[1]
    d = date(y, m, last_day)
    while d.weekday() != 3:
        d -= timedelta(days=1)
    return d

def fallback_monthly_expiries(base_date=TODAY):
    candidates = []
    for dm in range(-1, 4):
        raw_m = base_date.month - 1 + dm
        y = base_date.year + raw_m // 12
        m = raw_m % 12 + 1
        candidates.append(last_thursday(y, m))
    return sorted(set(c for c in candidates if c > base_date))

def nearest_available_expiry(expiries, target_days, base_date=TODAY):
    target = base_date + timedelta(days=target_days)
    future = [exp for exp in expiries if exp > base_date]
    if not future:
        raise ValueError("No future expiries available for target selection.")
    nearest = min(future, key=lambda exp: abs((exp - target).days))
    max_days = max((exp - base_date).days for exp in future)
    has_coverage = max_days >= target_days
    return {
        'date'         : nearest,
        'days'         : max(1, (nearest - base_date).days),
        'T'            : max(1, (nearest - base_date).days) / 365.0,
        'has_coverage' : has_coverage,
        'gap_days'     : abs((nearest - target).days),
        'target_date'  : target,
    }

expiry_map = {}
for ticker, name in STOCKS.items():
    expiry_map[ticker] = {}
    expiry_source = (available_expiries[ticker]
                     if available_expiries.get(ticker)
                     else fallback_monthly_expiries())

    print(f"\n  {name}:")
    for td in TARGET_DAYS:
        meta = nearest_available_expiry(expiry_source, td)
        exp = meta['date']
        expiry_map[ticker][td] = meta
        source_tag = "NSE Live" if available_expiries.get(ticker) else "Fallback"
        print(f"  Target ~{td}d → Nearest expiry: {exp} "
              f"({meta['days']} cal. days | T = {meta['T']:.4f} yr | {source_tag})")
        if not meta['has_coverage']:
            print(f"    ⚠ No listed expiry at or beyond ~{td}d for {name}; "
                  f"using nearest available contract ({meta['days']}d) instead.")

# ── Strike selection ──────────────────────────────────────────
# ATM      : strike closest to spot from the selected expiry chain
# OTM Call : nearest strike at least ~5% above spot
# OTM Put  : nearest strike at least ~5% below spot

LOT_SIZE = {
    'LT.NS'        : 25,   # NSE lot size Apr 2026 — verify on NSE website
    'DRREDDY.NS'   : 125,
}
STRIKE_STEP = {
    'LT.NS'        : 100,  # ₹100 strike interval for L&T
    'DRREDDY.NS'   : 50,   # ₹50 for Dr. Reddy's
}

def round_to_step(x, step):
    return round(x / step) * step

def pick_nearest_liquid_strike(df_candidates, target_K):
    if df_candidates.empty:
        return None

    df = df_candidates.copy()
    numeric_cols = ['LTP', 'bid_qty', 'bid', 'ask', 'ask_qty', 'OI', 'volume']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df.get(col, np.nan), errors='coerce').fillna(0)

    # Treat a strike as "liquid enough" if the chain shows any trade,
    # visible quote, queue quantity, open interest, or volume.
    # This is the key fix for thin names like Dr. Reddy's: do not force
    # a mathematically neat strike if the market is dead at that strike.
    df['has_quote_signal'] = (
        (df['LTP'] > 0) |
        (df['bid_qty'] > 0) |
        (df['ask_qty'] > 0) |
        (df['bid'] > 0) |
        (df['ask'] > 0) |
        (df['OI'] > 0) |
        (df['volume'] > 0)
    )
    liquid = df[df['has_quote_signal']].copy()
    if liquid.empty:
        return None

    liquid['target_gap'] = (liquid['strike'] - target_K).abs()
    liquid = liquid.sort_values(
        by=['target_gap', 'LTP', 'bid_qty', 'ask_qty', 'OI', 'volume', 'strike'],
        ascending=[True, False, False, False, False, False, True]
    )
    return liquid.iloc[0]

def select_options_for(ticker, td):
    S        = spot_live[ticker]
    exp_meta = expiry_map[ticker][td]
    T        = exp_meta['T']
    exp      = exp_meta['date']
    step     = STRIKE_STEP[ticker]

    atm_K_fallback  = round_to_step(S, step)
    otmc_K_fallback = round_to_step(S * 1.075, step)
    otmp_K_fallback = round_to_step(S * 0.925, step)
    if otmc_K_fallback <= atm_K_fallback: otmc_K_fallback = atm_K_fallback + step
    if otmp_K_fallback >= atm_K_fallback: otmp_K_fallback = atm_K_fallback - step

    result = []
    # Assignment grid: ATM Call near spot, one OTM Call above spot,
    # and one OTM Put below spot.
    desired = [('ATM Call', S, 'CE'),
               ('OTM Call', S * 1.075, 'CE'),
               ('OTM Put',  S * 0.925, 'PE')]

    for label, target_K, opt_type in desired:
        K = None
        mkt_ltp = None
        bid = np.nan
        ask = np.nan
        data_source = None

        if oc_data[ticker] is not None:
            df_oc = oc_data[ticker]
            df_exp = df_oc[(df_oc['expiry_dt'] == exp) &
                           (df_oc['type'] == opt_type)].copy()

            if not df_exp.empty:
                if label == 'OTM Call':
                    candidates = df_exp[df_exp['strike'] >= S * 1.05].copy()
                elif label == 'OTM Put':
                    candidates = df_exp[df_exp['strike'] <= S * 0.95].copy()
                else:
                    candidates = df_exp.copy()

                if candidates.empty:
                    candidates = df_exp.copy()

                # Prefer the intended ATM/OTM region first. If that region
                # has no quote signal, relax to the full expiry chain for
                # the same option type before giving up.
                chosen = pick_nearest_liquid_strike(candidates, target_K)
                if chosen is None:
                    chosen = pick_nearest_liquid_strike(df_exp, target_K)
                if chosen is None:
                    # Final fallback: keep the nearest theoretical strike
                    # so pricing can continue even if the live chain is empty.
                    candidates['target_gap'] = (candidates['strike'] - target_K).abs()
                    candidates['ltp_missing'] = candidates['LTP'].isna().astype(int)
                    candidates['ltp_zero'] = (candidates['LTP'].fillna(0) <= 0).astype(int)
                    candidates = candidates.sort_values(
                        by=['target_gap', 'ltp_missing', 'ltp_zero', 'strike'],
                        ascending=[True, True, True, True]
                    )
                    chosen = candidates.iloc[0]

                K = float(chosen['strike'])
                ltp_val = chosen['LTP']
                bid = pd.to_numeric(chosen.get('bid', np.nan), errors='coerce')
                ask = pd.to_numeric(chosen.get('ask', np.nan), errors='coerce')
                # Quote hierarchy: actual traded LTP if available; otherwise
                # derive a market proxy from the best visible bid/ask.
                if pd.notna(ltp_val) and ltp_val > 0:
                    mkt_ltp = float(ltp_val)
                    data_source = 'NSE Live LTP'
                elif pd.notna(bid) and bid > 0 and pd.notna(ask) and ask > 0:
                    mkt_ltp = float((bid + ask) / 2.0)
                    data_source = 'NSE Bid-Ask Mid'
                elif pd.notna(ask) and ask > 0:
                    mkt_ltp = float(ask)
                    data_source = 'NSE Best Ask'
                elif pd.notna(bid) and bid > 0:
                    mkt_ltp = float(bid)
                    data_source = 'NSE Best Bid'

        if K is None:
            if label == 'ATM Call':
                K = atm_K_fallback
            elif label == 'OTM Call':
                K = otmc_K_fallback
            else:
                K = otmp_K_fallback

        result.append({
            'label'      : label,   'strike'     : K,
            'opt_type'   : opt_type,'mkt_ltp'    : mkt_ltp,
            'bid'        : bid,     'ask'        : ask,
            'data_source': data_source,
            'T'          : T,       'S'          : S,
            'moneyness'  : (K / S - 1) * 100,
            'expiry'     : str(exp),'target_days': td,
        })
    return result

option_grid = {}
for ticker, name in STOCKS.items():
    option_grid[ticker] = {}
    S = spot_live[ticker]
    print(f"\n  {name} | Spot S = ₹{S:.2f}")
    for td in TARGET_DAYS:
        opts = select_options_for(ticker, td)
        option_grid[ticker][td] = opts
        print(f"\n    Expiry ~{td}d → {expiry_map[ticker][td]['date']} "
              f"({expiry_map[ticker][td]['days']}d | T={expiry_map[ticker][td]['T']:.4f}yr)")
        if not expiry_map[ticker][td]['has_coverage']:
            print("      ⚠ Requested maturity is unavailable in the live chain; "
                  "this row uses the nearest shorter-dated expiry.")
        for o in opts:
            if o['mkt_ltp']:
                src = o.get('data_source', 'NSE market quote')
                ltp_str = f"₹{o['mkt_ltp']:.2f} ({src})"
            else:
                ltp_str = "⚠ N/A (will use synthetic)"
            print(f"      {o['label']:<12}: K=₹{o['strike']:>7.0f} "
                  f"({o['moneyness']:+.2f}%) | NSE LTP = {ltp_str}")

# ============================================================
# SECTION 13 — BLACK–SCHOLES–MERTON PRICING ENGINE
# ============================================================
# BSM assumptions documented (required for full marks):
#   1. Geometric Brownian Motion (log-normal returns)
#   2. Constant volatility  ← relaxed in Sec 15 via GARCH
#   3. Continuous, frictionless trading
#   4. Constant risk-free rate (6.90%)
#   5. No dividends (or use S·e^{-qT} if dividend yield known)
#   6. European-style exercise
#      ⚠ NSE stock options are AMERICAN-style → BSM slightly
#        underprices puts (missing early-exercise premium).
#        Limitation flagged in interpretation below.
# ============================================================

print("\n" + "="*60)
print("SECTION 13: BSM PRICING ENGINE & SANITY CHECKS")
print("="*60)

def bsm_d1d2(S, K, T, r, σ):
    if T <= 1e-10 or σ <= 1e-10 or S <= 0 or K <= 0:
        return np.nan, np.nan
    d1 = (np.log(S / K) + (r + 0.5 * σ**2) * T) / (σ * np.sqrt(T))
    return d1, d1 - σ * np.sqrt(T)

def bsm_price(S, K, T, r, σ, opt_type):
    d1, d2 = bsm_d1d2(S, K, T, r, σ)
    if np.isnan(d1): return np.nan
    if opt_type == 'CE':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bsm_greeks(S, K, T, r, σ, opt_type):
    d1, d2 = bsm_d1d2(S, K, T, r, σ)
    if np.isnan(d1):
        return {k: np.nan for k in ['delta','gamma','vega','theta','rho']}
    n_d1  = norm.pdf(d1)
    gamma = n_d1 / (S * σ * np.sqrt(T))
    vega  = S * n_d1 * np.sqrt(T) / 100  # per 1 pp change in vol
    if opt_type == 'CE':
        delta = norm.cdf(d1)
        theta = (-(S * n_d1 * σ) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * n_d1 * σ) / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        rho   = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
    return {'delta': delta, 'gamma': gamma, 'vega': vega,
            'theta': theta, 'rho': rho}

# Put-Call Parity sanity check
print("\n  Put-Call Parity Check (C - P = S - K·e^{-rT}):")
for ticker, name in STOCKS.items():
    S  = spot_live[ticker]
    K  = next(o['strike'] for o in option_grid[ticker][30]
              if o['label'] == 'ATM Call')
    T  = expiry_map[ticker][30]['T']
    σ  = hist_vol[ticker]
    C  = bsm_price(S, K, T, RISK_FREE, σ, 'CE')
    P  = bsm_price(S, K, T, RISK_FREE, σ, 'PE')
    err = abs((C - P) - (S - K * np.exp(-RISK_FREE * T)))
    mark = "✅" if err < 0.001 else "❌ ERROR"
    print(f"  {name}: C-P={C-P:.4f} | S-Ke^(-rT)={S - K*np.exp(-RISK_FREE*T):.4f} | "
          f"Error={err:.8f}  {mark}")

# ============================================================
# SECTION 14 — IMPLIED VOLATILITY (Brent's Method)
# ============================================================

print("\n" + "="*60)
print("SECTION 14: IMPLIED VOLATILITY")
print("="*60)
print("""
  IV = σ* such that BSM(σ*) = Market Price
  Interpretation:
    IV > σ_hist → market pricing MORE uncertainty than history
    IV < σ_hist → market is complacent (often precedes vol spikes)
""")

def implied_vol(mkt_price, S, K, T, r, opt_type,
                sigma_lo=1e-6, sigma_hi=10.0, tol=1e-7):
    if mkt_price is None or np.isnan(mkt_price) or mkt_price <= 0:
        return np.nan
    try:
        f_lo = bsm_price(S, K, T, r, sigma_lo, opt_type) - mkt_price
        f_hi = bsm_price(S, K, T, r, sigma_hi, opt_type) - mkt_price
        if f_lo * f_hi > 0:
            return np.nan
        return brentq(lambda σ: bsm_price(S, K, T, r, σ, opt_type) - mkt_price,
                      sigma_lo, sigma_hi, xtol=tol, maxiter=1000)
    except Exception:
        return np.nan

# ============================================================
# SECTION 15 — GARCH(1,1) VOLATILITY [OPTIONAL]
# ============================================================
# Model: σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
#   ω  = long-run variance component
#   α  = ARCH term (sensitivity to past shocks)
#   β  = GARCH term (persistence of variance)
#   α+β → 1 = high persistence (typical for equities)
#
# Term-structure formula used for option pricing:
#   σ²_j = ω + (α+β)·σ²_{j-1}  (forward projection without new shocks)
#   σ_avg = √[ (1/T) Σ_{j=1}^{T} σ²_j × 252 ]  (annualised)
# ============================================================

print("\n" + "="*60)
print("SECTION 15: GARCH(1,1) VOLATILITY [OPTIONAL]")
print("="*60)

try:
    from arch import arch_model
    GARCH_OK = True
    print("  arch library available — fitting GARCH(1,1).\n")
except ImportError:
    GARCH_OK = False
    print("  ⚠  arch not installed. Run: pip install arch")

garch_vol     = {}
garch_results = {}

if GARCH_OK:
    for ticker, name in STOCKS.items():
        print(f"  {'─'*50}")
        print(f"  {name} — GARCH(1,1) fit")
        print(f"  {'─'*50}")

        ret_pct = data[ticker]['Log_Return'].dropna() * 100  # in % for numerical stability

        am  = arch_model(ret_pct, vol='Garch', p=1, q=1, dist='Normal', mean='Constant')
        res = am.fit(disp='off', show_warning=False)
        garch_results[ticker] = res

        ω = res.params['omega']
        α = res.params['alpha[1]']
        β = res.params['beta[1]']

        # Long-run (unconditional) variance
        if (α + β) < 1:
            lr_var_pct2 = ω / (1 - α - β)
            lr_vol      = np.sqrt(lr_var_pct2 * 252) / 100
        else:
            lr_vol = hist_vol[ticker]  # IGARCH: fall back to σ_hist

        # Today's conditional variance (in %²/day)
        σ2_0 = res.conditional_volatility.iloc[-1] ** 2

        def garch_term_vol(σ2_0, ω, α, β, n_days):
            """
            Forward-project GARCH variance n_days ahead without new shocks:
              σ²_j = ω + (α+β)·σ²_{j-1}
            Returns the annualised average vol over the horizon.
            """
            lr = ω / (1 - α - β) if (α + β) < 1 else σ2_0
            var_sum, σ2 = 0, σ2_0
            for _ in range(n_days):
                var_sum += σ2
                σ2 = ω + (α + β) * σ2
            avg_daily_var = var_sum / n_days   # average daily variance (%²/day)
            return np.sqrt(avg_daily_var * 252) / 100  # annualised decimal

        td_30 = max(1, int(expiry_map[ticker][30]['days'] * 252 / 365))
        td_60 = max(1, int(expiry_map[ticker][60]['days'] * 252 / 365))

        gv_30 = garch_term_vol(σ2_0, ω, α, β, td_30)
        gv_60 = garch_term_vol(σ2_0, ω, α, β, td_60)

        garch_vol[ticker] = {'LR': lr_vol, '30d': gv_30, '60d': gv_60}

        print(f"\n  GARCH(1,1) Parameters:")
        print(f"    ω  (omega) = {ω:.6f}  [base variance component]")
        print(f"    α  (alpha) = {α:.6f}  [ARCH: sensitivity to shocks]")
        print(f"    β  (beta)  = {β:.6f}  [GARCH: variance persistence]")
        print(f"    α + β      = {α+β:.6f}  [total persistence; <1 = stationary]")
        print(f"\n  Volatility Estimates:")
        print(f"    σ_hist (6m)         = {hist_vol[ticker]*100:.2f}%")
        print(f"    σ_GARCH (long-run)  = {lr_vol*100:.2f}%")
        print(f"    σ_GARCH (~30d term) = {gv_30*100:.2f}%")
        print(f"    σ_GARCH (~60d term) = {gv_60*100:.2f}%")
        print(f"    AIC = {res.aic:.2f} | BIC = {res.bic:.2f}")

        if α + β > 0.98:
            half_life = np.log(0.5) / np.log(α + β)
            print(f"\n  ⚠  α+β = {α+β:.4f} ≈ 1 → near-IGARCH behaviour.")
            print(f"     Vol shock half-life ≈ {half_life:.1f} trading days.")
            print(f"     Long-run vol estimate is unreliable; use term structure.")

# ============================================================
# SECTION 16 — SYNTHETIC LTPs (fallback when NSE quote unavailable)
# ============================================================
# Synthetic smile: ATM at σ_hist, OTM Put +3%, OTM Call +1%
# Consistent with Rubinstein (1994) equity smirk observation.
# IMPORTANT: Prefer live NSE quotes when available; synthetic is fallback only.
# ============================================================

def generate_synthetic_ltp(S, K, T, r, σ_hist, opt_type):
    if opt_type == 'CE':
        skew_adj = 0.01 if K > S * 1.01 else 0.0
    else:
        skew_adj = 0.03 if K < S * 0.99 else 0.0
    return bsm_price(S, K, T, r, σ_hist + skew_adj, opt_type)

print("\n" + "="*60)
print("SECTION 16: FILLING MISSING LTPs")
print("="*60)

for ticker, name in STOCKS.items():
    for td in TARGET_DAYS:
        for o in option_grid[ticker][td]:
            if o['mkt_ltp'] is None:
                o['mkt_ltp']  = generate_synthetic_ltp(
                    o['S'], o['strike'], o['T'],
                    RISK_FREE, hist_vol[ticker], o['opt_type'])
                o['is_synth'] = True
                o['data_source'] = 'Synthetic BSM fallback'
            else:
                o['is_synth'] = False

# ============================================================
# SECTION 17 — FULL OPTION PRICING TABLE
# ============================================================

print("\n" + "="*60)
print("SECTION 17: FULL OPTION PRICING TABLE")
print("="*60)

all_rows = []

for ticker, name in STOCKS.items():
    σ_hist = hist_vol[ticker]
    S      = spot_live[ticker]

    for td in TARGET_DAYS:
        exp_meta = expiry_map[ticker][td]
        T   = exp_meta['T']
        exp = exp_meta['date']

        for o in option_grid[ticker][td]:
            K, opt_type, ltp = o['strike'], o['opt_type'], o['mkt_ltp']

            bsm_hist  = bsm_price(S, K, T, RISK_FREE, σ_hist, opt_type)
            greeks_h  = bsm_greeks(S, K, T, RISK_FREE, σ_hist, opt_type)
            iv        = implied_vol(ltp, S, K, T, RISK_FREE, opt_type)

            bsm_garch = σ_garch = np.nan
            if GARCH_OK and ticker in garch_vol:
                σ_garch   = garch_vol[ticker][f'{td}d']
                bsm_garch = bsm_price(S, K, T, RISK_FREE, σ_garch, opt_type)

            dev_hist  = (bsm_hist  - ltp) / ltp * 100 if ltp and ltp > 0 else np.nan
            dev_garch = ((bsm_garch - ltp) / ltp * 100
                         if (ltp and ltp > 0 and not np.isnan(bsm_garch)) else np.nan)

            all_rows.append({
                'Stock'            : name,
                'Ticker'           : ticker,
                'Maturity'         : f'~{td}d',
                'Requested Days'   : td,
                'Expiry Date'      : str(exp),
                'Actual Days'      : exp_meta['days'],
                'Expiry Coverage'  : ('Exact/Longer Available'
                                      if exp_meta['has_coverage']
                                      else 'No expiry >= target; nearest shorter used'),
                'T (yrs)'          : round(T, 4),
                'Option Label'     : o['label'],
                'Option Type'      : opt_type,
                'Data Source'      : o.get('data_source', 'NSE market quote'),
                'Spot S (₹)'       : round(S, 2),
                'Strike K (₹)'     : int(K),
                'Moneyness (%)'    : round(o['moneyness'], 2),
                'Mkt Price (₹)'    : round(ltp, 2) if ltp else np.nan,
                'σ_hist (%)'       : round(σ_hist * 100, 2),
                'BSM_hist (₹)'     : round(bsm_hist, 2),
                'BSM_hist Dev (%)' : round(dev_hist,  2) if not np.isnan(dev_hist) else np.nan,
                'Imp Vol (%)'      : round(iv * 100, 2) if not np.isnan(iv) else np.nan,
                'IV vs σhist (pp)' : round((iv - σ_hist) * 100, 2) if not np.isnan(iv) else np.nan,
                'σ_GARCH (%)'      : round(σ_garch * 100, 2) if not np.isnan(σ_garch) else np.nan,
                'BSM_GARCH (₹)'    : round(bsm_garch, 2) if not np.isnan(bsm_garch) else np.nan,
                'GARCH Dev (%)'    : round(dev_garch, 2) if not np.isnan(dev_garch) else np.nan,
                'Delta'            : round(greeks_h['delta'], 4),
                'Gamma'            : round(greeks_h['gamma'], 6),
                'Vega (₹/1%vol)'   : round(greeks_h['vega'],  4),
                'Theta (₹/day)'    : round(greeks_h['theta'],  4),
            })

pricing_df = pd.DataFrame(all_rows)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 240)
pd.set_option('display.float_format', '{:.2f}'.format)

display_main = ['Stock','Maturity','Requested Days','Actual Days','Expiry Coverage',
                'Option Label','Option Type','Spot S (₹)','Strike K (₹)',
                'Moneyness (%)','Mkt Price (₹)','σ_hist (%)','BSM_hist (₹)',
                'BSM_hist Dev (%)','Imp Vol (%)','σ_GARCH (%)',
                'BSM_GARCH (₹)','GARCH Dev (%)']

display_greeks = ['Stock','Maturity','Option Label',
                  'Mkt Price (₹)','Delta','Gamma','Vega (₹/1%vol)','Theta (₹/day)']

print("\n  ── OPTION PRICING TABLE ──")
print(pricing_df[display_main].to_string(index=False))
print("\n  ── GREEKS TABLE ──")
print(pricing_df[display_greeks].to_string(index=False))

pricing_df.to_csv(OUTPUT_DIR / 'Part_B_Option_Pricing_Table.csv', index=False)
print("\n✅ Saved: Part_B_Option_Pricing_Table.csv")

# ============================================================
# SECTION 18 — PLOTS
# ============================================================

# ── PLOT B1 — BSM Price vs Volatility Input ──────────────────
vol_range   = np.linspace(0.05, 0.80, 76)
line_styles = {'ATM Call':('#1d3557','-',2.0), 'OTM Call':('#457b9d','--',1.6),
               'OTM Put':('#e63946','-',1.6)}

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('PLOT B1 — BSM Option Price vs Volatility Input\n'
             'Solid=σ_hist | Dashed=σ_GARCH | Dots=Implied Vol level',
             fontweight='bold', fontsize=12)

for row_idx, (ticker, name) in enumerate(STOCKS.items()):
    for col_idx, td in enumerate(TARGET_DAYS):
        ax = axes[row_idx, col_idx]
        T  = expiry_map[ticker][td]['T']
        S  = spot_live[ticker]

        for o in option_grid[ticker][td]:
            K, opt_type, label = o['strike'], o['opt_type'], o['label']
            prices = [bsm_price(S, K, T, RISK_FREE, σ, opt_type) for σ in vol_range]
            c, ls, lw = line_styles.get(label, ('grey', '-', 1.2))
            ax.plot(vol_range * 100, prices, color=c, linestyle=ls, lw=lw, label=label)
            iv_val = implied_vol(o['mkt_ltp'], S, K, T, RISK_FREE, opt_type)
            if not np.isnan(iv_val):
                ax.plot(iv_val*100, bsm_price(S,K,T,RISK_FREE,iv_val,opt_type),
                        'o', color=c, markersize=5)

        σ_h = hist_vol[ticker]
        ax.axvline(σ_h*100, color='black', linestyle='-', lw=1.2,
                   label=f'σ_hist={σ_h*100:.1f}%')
        if GARCH_OK and ticker in garch_vol:
            σ_g = garch_vol[ticker][f'{td}d']
            ax.axvline(σ_g*100, color='purple', linestyle='--', lw=1.2,
                       label=f'σ_GARCH={σ_g*100:.1f}%')
        ax.set_title(f'{name} — ~{td}d', fontweight='bold')
        ax.set_xlabel('Volatility Input (%)')
        ax.set_ylabel('BSM Price (₹)')
        ax.legend(fontsize=8, loc='upper left')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot_B1_vol_sensitivity.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot B1 saved")

# ── PLOT B2 — Market vs BSM_hist vs BSM_GARCH Bar Chart ──────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('PLOT B2 — Market Price vs BSM (σ_hist) vs BSM (σ_GARCH)\n'
             'Annotations show % deviation from market price', fontweight='bold')
bar_colors = {'Market':'#2a9d8f', 'BSM_hist':'#1d3557', 'BSM_GARCH':'#e63946'}

for col_idx, (ticker, name) in enumerate(STOCKS.items()):
    ax  = axes[col_idx]
    sub = pricing_df[pricing_df['Ticker'] == ticker].copy()
    n   = len(sub);  x = np.arange(n);  w = 0.25
    x_labels = [f"{r['Maturity']}\n{r['Option Label']}" for _, r in sub.iterrows()]

    ax.bar(x - w, sub['Mkt Price (₹)'].astype(float), width=w,
           color=bar_colors['Market'], alpha=0.85, label='Market')
    ax.bar(x,     sub['BSM_hist (₹)'].astype(float), width=w,
           color=bar_colors['BSM_hist'], alpha=0.85, label='BSM (σ_hist)')
    gc = sub['BSM_GARCH (₹)']
    if gc.notna().any():
        ax.bar(x + w, gc.astype(float), width=w,
               color=bar_colors['BSM_GARCH'], alpha=0.85, label='BSM (σ_GARCH)')
    for xi, (_, row) in zip(x, sub.iterrows()):
        dev = row['BSM_hist Dev (%)']
        if pd.notna(dev):
            ax.annotate(f"{dev:+.1f}%",
                        xy=(xi, float(row['BSM_hist (₹)'])),
                        xytext=(0, 4), textcoords='offset points',
                        ha='center', fontsize=7, color=bar_colors['BSM_hist'])
    ax.set_xticks(x);  ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_title(f'{name}', fontweight='bold')
    ax.set_ylabel('Option Price (₹)')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot_B2_price_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot B2 saved")

# ── PLOT B3 — Implied Volatility Smile / Skew ────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('PLOT B3 — Implied Volatility Smile / Skew\n'
             'Dashed = σ_hist (flat BSM assumption)', fontweight='bold')

marker_map = {30: 'o-', 60: 's--'}
color_td   = {30: '#1d3557', 60: '#e63946'}

for col_idx, (ticker, name) in enumerate(STOCKS.items()):
    ax = axes[col_idx]
    for td in TARGET_DAYS:
        ivs, moneys = [], []
        for o in option_grid[ticker][td]:
            iv = implied_vol(o['mkt_ltp'], o['S'], o['strike'],
                             o['T'], RISK_FREE, o['opt_type'])
            if not np.isnan(iv):
                ivs.append(iv * 100)
                moneys.append(o['moneyness'])
        if ivs:
            pairs  = sorted(zip(moneys, ivs))
            ax.plot([p[0] for p in pairs], [p[1] for p in pairs],
                    marker_map[td], color=color_td[td], lw=1.8,
                    markersize=8, label=f'~{td}d IV')

    ax.axhline(hist_vol[ticker]*100, color='black', linestyle='--', lw=1.2,
               label=f'σ_hist={hist_vol[ticker]*100:.1f}%')
    if GARCH_OK and ticker in garch_vol:
        ax.axhline(garch_vol[ticker]['30d']*100, color='purple',
                   linestyle=':', lw=1.2,
                   label=f'σ_GARCH(30d)={garch_vol[ticker]["30d"]*100:.1f}%')
    ax.axvline(0, color='grey', lw=0.8, linestyle=':')
    ax.set_title(f'{name}', fontweight='bold')
    ax.set_xlabel('Moneyness: (K/S – 1) ×100 %')
    ax.set_ylabel('Implied Volatility (%)')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'plot_B3_iv_smile.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ Plot B3 saved (IV smile / skew)")

# ── PLOT B4 — GARCH Conditional Vol vs Log Returns ───────────
if GARCH_OK:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle('PLOT B4 — GARCH(1,1) Conditional Volatility vs Log Returns',
                 fontweight='bold')
    for col_idx, (ticker, name) in enumerate(STOCKS.items()):
        ax1 = axes[col_idx];  ax2 = ax1.twinx()
        res    = garch_results[ticker]
        ret    = data[ticker]['Log_Return'].dropna()
        cond_v = res.conditional_volatility / 100 * np.sqrt(252)
        ax1.bar(ret.index, ret*100, color=COLORS[ticker], alpha=0.35,
                width=1, label='Log Return (%)')
        ax2.plot(cond_v.index, cond_v*100, color='darkred', lw=1.5,
                 label='GARCH Cond. Vol (%)')
        ax2.axhline(hist_vol[ticker]*100, color='black', linestyle='--',
                    lw=1.0, label=f'σ_hist={hist_vol[ticker]*100:.1f}%')
        ax2.grid(False)
        ax1.set_ylabel('Log Return (%)', color=COLORS[ticker])
        ax2.set_ylabel('Ann. Cond. Vol (%)', color='darkred')
        ax1.set_title(f'{name}', fontweight='bold')
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
        ax1.tick_params(axis='x', rotation=30)
        h1,l1 = ax1.get_legend_handles_labels()
        h2,l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1+h2, l1+l2, fontsize=8, loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plot_B4_garch_cond_vol.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Plot B4 saved (GARCH cond. vol)")

# ── PLOT B5 — Volatility Term Structure ──────────────────────
if GARCH_OK:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('PLOT B5 — Volatility Term Structure (30d vs 60d)\n'
                 'σ_hist (flat) | σ_GARCH (mean-reverting) | Implied Vols',
                 fontweight='bold')
    for col_idx, (ticker, name) in enumerate(STOCKS.items()):
        ax = axes[col_idx]
        ax.axhline(hist_vol[ticker]*100, color='black', linestyle='-', lw=1.5,
                   label=f'σ_hist={hist_vol[ticker]*100:.1f}%')
        garch_pts = [garch_vol[ticker][f'{td}d']*100 for td in [30, 60]]
        ax.plot([30,60], garch_pts, 'o--', color='purple', lw=1.8,
                markersize=8, label='σ_GARCH (term)')
        for td in TARGET_DAYS:
            ivs = [implied_vol(o['mkt_ltp'], o['S'], o['strike'],
                               o['T'], RISK_FREE, o['opt_type'])
                   for o in option_grid[ticker][td]]
            ivs = [iv*100 for iv in ivs if not np.isnan(iv)]
            if ivs:
                ax.scatter([td]*len(ivs), ivs, marker='D', s=60, zorder=5,
                           label=f'IV (~{td}d)' if td == 30 else None)
        ax.set_title(f'{name}', fontweight='bold')
        ax.set_xlabel('Days to Expiry')
        ax.set_ylabel('Annualised Volatility (%)')
        ax.set_xticks([30, 60])
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plot_B5_vol_term_structure.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Plot B5 saved (vol term structure)")

# ============================================================
# SECTION 19 — VOLATILITY SENSITIVITY TABLE
# ============================================================
# Directly answers: "How sensitive are option prices to vol input?"
# Shocks: σ_hist ± 5%, ± 10%, and σ_GARCH as alternative
# ============================================================

print("\n" + "="*60)
print("SECTION 19: VOLATILITY SENSITIVITY — PRICE TABLE (₹)")
print("="*60)

for ticker, name in STOCKS.items():
    S      = spot_live[ticker]
    σ_h    = hist_vol[ticker]
    σ_g_30 = garch_vol[ticker]['30d'] if (GARCH_OK and ticker in garch_vol) else σ_h
    σ_g_60 = garch_vol[ticker]['60d'] if (GARCH_OK and ticker in garch_vol) else σ_h

    print(f"\n  {name}  (Spot = ₹{S:.2f})")
    print(f"  {'─'*95}")

    for td in TARGET_DAYS:
        T   = expiry_map[ticker][td]['T']
        σ_g = σ_g_30 if td == 30 else σ_g_60
        print(f"\n    Expiry ~{td}d | T={T:.4f}yr | σ_hist={σ_h*100:.1f}% | σ_GARCH={σ_g*100:.1f}%")
        print(f"    {'Option':<12} {'Base(₹)':>8} "
              f"{'σ-10%':>8} {'σ-5%':>8} {'σ+5%':>8} {'σ+10%':>8} "
              f"{'GARCH(₹)':>9} {'Vega(₹/1%)':>11}")
        print(f"    {'─'*95}")

        for o in option_grid[ticker][td]:
            K, opt_type, label = o['strike'], o['opt_type'], o['label']
            base_p  = bsm_price(S, K, T, RISK_FREE, σ_h,       opt_type)
            lo10_p  = bsm_price(S, K, T, RISK_FREE, σ_h - 0.10, opt_type)
            lo5_p   = bsm_price(S, K, T, RISK_FREE, σ_h - 0.05, opt_type)
            hi5_p   = bsm_price(S, K, T, RISK_FREE, σ_h + 0.05, opt_type)
            hi10_p  = bsm_price(S, K, T, RISK_FREE, σ_h + 0.10, opt_type)
            garch_p = bsm_price(S, K, T, RISK_FREE, σ_g,        opt_type)
            vega_v  = bsm_greeks(S, K, T, RISK_FREE, σ_h, opt_type)['vega']

            print(f"    {label:<12} {base_p:>8.2f} "
                  f"{lo10_p:>8.2f} {lo5_p:>8.2f} {hi5_p:>8.2f} {hi10_p:>8.2f} "
                  f"{garch_p:>9.2f} {vega_v:>11.4f}")

pricing_df.to_csv(OUTPUT_DIR / 'Part_B_Option_Pricing_Table.csv', index=False)

# ============================================================
# SECTION 20 — COMPLETION & INTERPRETATION
# ============================================================

print("\n" + "="*60)
print("✅  PART B COMPLETE")
print("="*60)
print("""
FILES SAVED:
  Part_A_Summary_Statistics.csv
  Part_B_Option_Pricing_Table.csv
  plot_B1_vol_sensitivity.png
  plot_B2_price_comparison.png
  plot_B3_iv_smile.png
  plot_B4_garch_cond_vol.png      (if GARCH available)
  plot_B5_vol_term_structure.png  (if GARCH available)
  plot5b_qqplot.png               (Part A addition)

KEY OUTPUTS:
  • Option Pricing Table: 12 options (2 stocks × 2 maturities × 3 strikes)
  • BSM prices with σ_hist and σ_GARCH; Implied Vols; full Greeks
  • Sensitivity table: price impact of σ ± 5%, ± 10%
  • Volatility term structure: σ_hist vs σ_GARCH vs IV
""")

print("""
╔══════════════════════════════════════════════════════════════╗
║          PART B — INTERPRETATION GUIDE                       ║
╚══════════════════════════════════════════════════════════════╝

1. VOLATILITY INPUTS: σ_hist vs σ_GARCH
────────────────────────────────────────────────────────────
• Fill in actual numbers from your output for full marks.
• L&T is the liquid stock and Dr. Reddy's is the illiquid stock
  based on turnover and Amihud from Part A.
• Liquidity does NOT imply lower realised volatility.
  In this sample, compare the printed σ_hist values directly.
• GARCH(1,1) persistence (α+β close to 1) confirms long-lived
  vol shocks in Indian equities.
• If σ_GARCH(30d) > σ_hist: recent market more volatile than
  6-month average → GARCH better captures near-term risk.
• If σ_GARCH(60d) < σ_GARCH(30d): mean reversion at work;
  longer-dated options priced with lower forward vol.

2. BSM vs MARKET PRICES
────────────────────────────────────────────────────────────
• ATM deviations should be small (<10%) if σ_hist ≈ ATM IV.
• OTM Puts: BSM likely UNDERPRICES market (put skew means
  market IV > σ_hist for downside protection demand).
• OTM Calls: smaller underpricing (equity skew is asymmetric).
• BSM limitations:
  (a) Constant vol assumption → ignores smile
  (b) American-style NSE options → early-exercise premium
  (c) Discrete dividends → potential overpricing of calls

3. LIQUID (L&T) vs ILLIQUID (DR. REDDY'S)
────────────────────────────────────────────────────────────
• Dr. Reddy's options: wider bid-ask, lower OI, noisier IV.
• Compare Dr. Reddy's IV with L&T IV only after checking that both
  rows use live market prices and comparable maturities.
• BSM deviations larger for Dr. Reddy's → jump risk not modelled.
• Hedging Dr. Reddy's with underlying is costlier (thin market).

4. VOL SENSITIVITY (Section 19)
────────────────────────────────────────────────────────────
• ATM options: highest Vega → most sensitive in ₹ terms.
• OTM options: lower absolute but higher percentage sensitivity.
• 60d > 30d in Vega only when a true longer-dated 60d contract exists.
  If both requested maturities map to the same expiry, that comparison
  is not meaningful.
• Dr. Reddy's options more expensive than L&T if σ_hist(DRREDDY) > σ_hist(LT).

5. IV SMILE (Plot B3)
────────────────────────────────────────────────────────────
• IV(OTM Put) > IV(ATM) > IV(OTM Call) = classic equity smirk.
• Steeper smirk for Dr. Reddy's: higher crash risk, lower liquidity.
• 30d vs 60d IV comparisons are only valid when the two maturities
  map to distinct listed expiries.

6. CONCLUSION: WHICH VOL INPUT IS BEST?
────────────────────────────────────────────────────────────
• Short-dated (30d), trending vol: σ_GARCH(30d) preferred.
• Long-dated (60d), mean-reverting: σ_hist or σ_GARCH(LR),
  but only if a true longer-dated contract is listed.
• Practitioners use IMPLIED VOL from market → zero model error
  by definition; BSM then used only for Greeks and relative
  value analysis (IV vs σ_hist identifies over/underpriced options).
""")
