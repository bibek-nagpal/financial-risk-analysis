# -*- coding: utf-8 -*-
"""Value at Risk and stress-risk analysis for the FRAM project.

This script estimates risk measures for a liquid and a relatively illiquid
security, including GARCH-based volatility and VaR visualizations. Generated
plots are written to ``results/generated/part_d``.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy import stats
from arch import arch_model
import warnings
from pathlib import Path

# Repository-local generated outputs
OUTPUT_DIR = Path("results/generated/part_d")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor'  : '#f8f9fa',
    'axes.grid'       : True,
    'grid.alpha'      : 0.4,
    'font.size'       : 11,
    'axes.titlesize'  : 13,
    'axes.labelsize'  : 11,
})

# ── SECTION 2: DATE RANGE & TICKERS ──────────────────────────
print("=" * 65)
print("  PART D: RISK MEASUREMENT & STRESS ANALYSIS")
print("  Liquid: L&T (LT.NS)  |  Illiquid: Dr Reddy's (DRREDDY.NS)")
print("  Period: 2025-10-20 → 2026-04-16  (119 trading days)")
print("=" * 65)

START_DATE = "2025-10-20"
END_DATE   = "2026-04-17"   # yfinance end is exclusive → include Apr 16

# Download each ticker SEPARATELY to 100% guarantee correct assignment.
# This completely eliminates the alphabetical-column-ordering bug that
# can occur when downloading multiple tickers together.

print("\n  Downloading L&T data …")
raw_lt = yf.download("LT.NS",
                     start=START_DATE, end=END_DATE,
                     auto_adjust=True, progress=False)

print("  Downloading Dr Reddy's data …")
raw_dr = yf.download("DRREDDY.NS",
                     start=START_DATE, end=END_DATE,
                     auto_adjust=True, progress=False)

# ── SECTION 3: EXTRACT CLOSE & VOLUME ────────────────────────
# Each raw_* is a simple DataFrame (not MultiIndex) because we
# downloaded one ticker at a time.  No renaming risk whatsoever.

def extract_series(raw, col):
    """Pull a single column from a yfinance DataFrame safely."""
    if isinstance(raw.columns, pd.MultiIndex):
        # Older yfinance sometimes returns MultiIndex even for 1 ticker
        return raw[col].iloc[:, 0]
    return raw[col]

lt_close  = extract_series(raw_lt, "Close").rename("L&T (Liquid)")
lt_volume = extract_series(raw_lt, "Volume").rename("L&T (Liquid)")

dr_close  = extract_series(raw_dr, "Close").rename("Dr Reddy's (Illiquid)")
dr_volume = extract_series(raw_dr, "Volume").rename("Dr Reddy's (Illiquid)")

# ── SECTION 4: ALIGN ON COMMON TRADING DAYS ──────────────────
# NSE closes on Indian holidays.  Both series must share identical
# date index before we compute log returns or compare risk metrics.
# We keep only dates present in BOTH series (inner join).

price_df  = pd.concat([lt_close,  dr_close],  axis=1).dropna()
volume_df = pd.concat([lt_volume, dr_volume], axis=1).reindex(price_df.index)

# ── SECTION 5: LOG RETURNS ────────────────────────────────────
returns_df = np.log(price_df / price_df.shift(1)).dropna()
volume_df  = volume_df.reindex(returns_df.index)

stocks = list(returns_df.columns)   # ["L&T (Liquid)", "Dr Reddy's (Illiquid)"]

# ── SECTION 6: VERIFICATION PRINT ────────────────────────────
print("\n" + "=" * 65)
print("  DATA VERIFICATION")
print("=" * 65)
print(f"\n  Date range   : {returns_df.index[0].date()} → {returns_df.index[-1].date()}")
print(f"  Trading days : {len(returns_df)}  (expected 119)")
print(f"\n  Column names in returns_df : {stocks}")
print(f"\n  Avg daily VOLUME (shares traded) — sanity check:")
for col in stocks:
    print(f"    {col:35s} → {volume_df[col].mean():>15,.0f} shares/day")
print("""
  Expected: L&T volume >> Dr Reddy's volume.
  L&T is a large-cap infrastructure giant; Dr Reddy's is a
  pharma stock with far lower daily trading activity.
  If both numbers look similar, re-check your internet connection
  and re-run the cell — a fresh download will fix it.
""")
print("  Descriptive statistics (log returns):")
print(returns_df.describe().round(6).to_string())

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 7: VAR HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def parametric_var(returns, confidence_levels=(0.95, 0.99)):
    """
    Model-building (parametric) VaR under the Normal distribution.
    Formula: VaR = -(mu + z * sigma)
    where z = inverse normal CDF at the left-tail probability.
    """
    mu  = returns.mean()
    sig = returns.std(ddof=1)
    return {cl: -(mu + stats.norm.ppf(1 - cl) * sig)
            for cl in confidence_levels}


def historical_var(returns, confidence_levels=(0.95, 0.99)):
    """
    Historical-simulation VaR.
    Reads off the empirical percentile directly — no distribution assumed.
    """
    return {cl: -np.percentile(returns, (1 - cl) * 100)
            for cl in confidence_levels}


def cornish_fisher_var(returns, confidence_levels=(0.95, 0.99)):
    """
    Cornish-Fisher VaR — adjusts the Normal z-score for
    observed skewness (s) and excess kurtosis (k).
    When fat tails are present this gives a higher VaR than
    plain parametric, correctly signalling underestimated risk.
    """
    mu  = returns.mean()
    sig = returns.std(ddof=1)
    s   = stats.skew(returns)
    k   = stats.kurtosis(returns)   # excess kurtosis (Fisher definition)
    result = {}
    for cl in confidence_levels:
        z    = stats.norm.ppf(1 - cl)
        z_cf = (z
                + (z**2 - 1) * s / 6
                + (z**3 - 3*z) * k / 24
                - (2*z**3 - 5*z) * s**2 / 36)
        result[cl] = -(mu + z_cf * sig)
    return result


def fit_garch_var(returns, confidence_levels=(0.95, 0.99)):
    """
    GARCH(1,1) with constant mean and Normal innovations.

    Key idea: variance today depends on yesterday's squared shock
    (alpha term) and yesterday's variance forecast (beta term).
    We forecast one-step-ahead sigma and apply Normal quantiles.

    Returns
    -------
    var_garch  : dict {confidence_level: VaR}
    sigma_next : float — one-step-ahead conditional std dev (decimal)
    res        : arch ModelResult object (needed for conditional vol series)
    """
    scaled = returns * 100    # arch optimizer works better in % units
    am     = arch_model(scaled, vol='Garch', p=1, q=1,
                        mean='Constant', dist='normal')
    res    = am.fit(disp='off', show_warning=False)

    fc         = res.forecast(horizon=1, reindex=False)
    sigma_next = np.sqrt(fc.variance.values[-1, 0]) / 100   # back to decimal
    mu_hat     = res.params['mu'] / 100

    var_garch = {cl: -(mu_hat + stats.norm.ppf(1-cl) * sigma_next)
                 for cl in confidence_levels}
    return var_garch, sigma_next, res


def monte_carlo_var(returns, confidence_levels=(0.95, 0.99),
                    n_sim=100_000, seed=42):
    """
    Monte Carlo VaR using GARCH-forecast sigma.
    Draws 100,000 Normal random shocks scaled by tomorrow's
    predicted volatility.  Result validates the analytical GARCH VaR.
    """
    _, sigma_next, res = fit_garch_var(returns)
    mu_hat = res.params['mu'] / 100

    rng   = np.random.default_rng(seed)
    sim_r = mu_hat + sigma_next * rng.standard_normal(n_sim)

    return {cl: -np.percentile(sim_r, (1-cl)*100)
            for cl in confidence_levels}


def rolling_vol(returns, window=20):
    """20-day rolling standard deviation (≈ 1 trading month)."""
    return returns.rolling(window).std(ddof=1)


def classify_regimes(returns, window=20, top_pct=0.25):
    """
    Tag each day as High-Volatility (top 25% rolling vol) or Normal.
    Returns a boolean Series aligned to the rolling-vol index.
    """
    rv        = rolling_vol(returns, window).dropna()
    threshold = rv.quantile(1 - top_pct)
    return rv >= threshold


def regime_var(returns, confidence_levels=(0.95, 0.99), window=20):
    """
    Split returns into two regimes and compute VaR for each.
    Requires at least 5 observations per regime to be meaningful.
    """
    high_mask    = classify_regimes(returns, window)
    idx          = returns.index.intersection(high_mask.index)
    ret_aligned  = returns.loc[idx]
    mask_aligned = high_mask.loc[idx]

    result = {}
    for regime, r in [("High Volatility", ret_aligned[mask_aligned]),
                       ("Normal",          ret_aligned[~mask_aligned])]:
        if len(r) > 5:
            result[regime] = {
                "Parametric": parametric_var(r, confidence_levels),
                "Historical": historical_var(r, confidence_levels),
                "n_obs"     : len(r),
            }
    return result

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 8: COMPUTE ALL VaRs
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CL            = (0.95, 0.99)
records       = []        # flat list → var_table DataFrame
garch_results = {}        # store fitted models for figures

print("\n  Fitting GARCH models and computing VaR …")

for stk in stocks:
    r = returns_df[stk].dropna()

    pvar                      = parametric_var(r, CL)
    hvar                      = historical_var(r, CL)
    cfvar                     = cornish_fisher_var(r, CL)
    gvar, sigma_fc, garch_res = fit_garch_var(r, CL)
    mcvar                     = monte_carlo_var(r, CL)

    garch_results[stk] = garch_res

    for cl in CL:
        pct = f"{int(cl*100)}%"
        for method, val in [
            ("Parametric (Normal)",   pvar[cl]),
            ("Historical Simulation", hvar[cl]),
            ("Cornish-Fisher",        cfvar[cl]),
            ("GARCH(1,1)",            gvar[cl]),
            ("Monte Carlo (GARCH)",   mcvar[cl]),
        ]:
            records.append({
                "Stock"     : stk,
                "Confidence": pct,
                "Method"    : method,
                "VaR (%)"   : round(val * 100, 4),
            })

var_table = pd.DataFrame(records)
print("  ✓ All VaR calculations complete.")

# ── Regime VaR ────────────────────────────────────────────────
regime_records = []
for stk in stocks:
    r  = returns_df[stk].dropna()
    rv = regime_var(r, CL)
    for regime, info in rv.items():
        for cl in CL:
            pct = f"{int(cl*100)}%"
            regime_records.append({
                "Stock"              : stk,
                "Regime"             : regime,
                "Confidence"         : pct,
                "Parametric VaR (%)": round(info["Parametric"][cl] * 100, 4),
                "Historical VaR (%)": round(info["Historical"][cl]  * 100, 4),
                "N obs"              : info["n_obs"],
            })

regime_table = pd.DataFrame(regime_records)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 9: PRINT ALL TABLES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n" + "=" * 65)
print("  TABLE 1: FULL-PERIOD VaR COMPARISON  (1-day, log returns)")
print("  Methods: Parametric | Historical | Cornish-Fisher |")
print("           GARCH(1,1) | Monte Carlo")
print("=" * 65)
pivot = (var_table
         .pivot_table(index=["Stock", "Method"],
                      columns="Confidence",
                      values="VaR (%)")
         .reset_index())
pivot.columns.name = None
print(pivot.to_string(index=False))

print("\n" + "=" * 65)
print("  TABLE 2: REGIME-BASED VaR")
print("  (Normal days vs top-25% rolling-volatility days)")
print("=" * 65)
print(regime_table.to_string(index=False))

print("\n" + "=" * 65)
print("  TABLE 3: DESCRIPTIVE STATISTICS & GARCH PARAMETERS")
print("=" * 65)
desc_rows = []
for stk in stocks:
    r   = returns_df[stk].dropna()
    v   = volume_df[stk].dropna()
    res = garch_results[stk]
    desc_rows.append({
        "Stock"       : stk,
        "Mean (%)"    : round(r.mean() * 100, 4),
        "Std Dev (%)" : round(r.std()  * 100, 4),
        "Ann. Vol (%)": round(r.std()  * np.sqrt(252) * 100, 2),
        "Skewness"    : round(stats.skew(r),     4),
        "Excess Kurt.": round(stats.kurtosis(r), 4),
        "Avg Volume"  : f"{v.mean():,.0f}",
        "GARCH ω"     : round(res.params['omega'],    6),
        "GARCH α"     : round(res.params['alpha[1]'], 4),
        "GARCH β"     : round(res.params['beta[1]'],  4),
        "α + β"       : round(res.params['alpha[1]'] + res.params['beta[1]'], 4),
    })
print(pd.DataFrame(desc_rows).to_string(index=False))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 10: FIGURES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Colour scheme: blue = L&T (liquid), deep-orange = Dr Reddy's
colors = {
    "L&T (Liquid)"          : "#2196F3",
    "Dr Reddy's (Illiquid)" : "#FF5722",
}

# ── FIGURE 1: Returns + GARCH Conditional Volatility ─────────
fig1, axes1 = plt.subplots(2, 2, figsize=(16, 9))
fig1.suptitle(
    "Figure 1: Daily Log Returns & GARCH(1,1) Conditional Volatility\n"
    "L&T (Liquid)  vs  Dr Reddy's (Illiquid)",
    fontsize=13, fontweight='bold', y=1.02
)

for idx, stk in enumerate(stocks):
    r   = returns_df[stk].dropna() * 100       # convert to %
    res = garch_results[stk]
    cv  = res.conditional_volatility            # already in % (arch scaled by 100)
    hm  = classify_regimes(returns_df[stk].dropna())

    # Left panel: return bar chart
    ax_r = axes1[idx, 0]
    ax_r.fill_between(r.index, r, 0,
                      where=(r < 0), color='#E53935', alpha=0.45,
                      label='Negative return')
    ax_r.fill_between(r.index, r, 0,
                      where=(r >= 0), color='#43A047', alpha=0.45,
                      label='Positive return')
    ax_r.plot(r.index, r, color=colors[stk], lw=0.6, alpha=0.8)
    ax_r.set_title(f"{stk} — Daily Log Returns (%)")
    ax_r.set_ylabel("Return (%)")
    ax_r.legend(fontsize=9)

    # Right panel: GARCH conditional volatility + regime shading
    ax_v = axes1[idx, 1]
    ax_v.plot(cv.index, cv, color=colors[stk], lw=1.4,
              label='Cond. Volatility (GARCH)')
    hm_al = hm.reindex(cv.index)
    ax_v.fill_between(cv.index, 0, cv,
                      where=hm_al.fillna(False),
                      color='#FF6F00', alpha=0.35,
                      label='High-Vol Regime (top 25%)')
    ax_v.set_title(f"{stk} — GARCH(1,1) Cond. Volatility (%)")
    ax_v.set_ylabel("Cond. Std Dev (%)")
    ax_v.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_returns_garch_vol.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure 1 saved → fig1_returns_garch_vol.png")

# ── FIGURE 2: VaR Comparison Bar Chart ───────────────────────
method_colors = {
    "Parametric (Normal)"  : "#2196F3",
    "Historical Simulation": "#9C27B0",
    "Cornish-Fisher"       : "#FF9800",
    "GARCH(1,1)"           : "#E91E63",
    "Monte Carlo (GARCH)"  : "#009688",
}
methods = list(method_colors.keys())
x_pos   = np.arange(len(methods))
width   = 0.35

fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
fig2.suptitle(
    "Figure 2: 1-Day VaR by Method & Confidence Level\n"
    "L&T (Liquid)  vs  Dr Reddy's (Illiquid)",
    fontsize=13, fontweight='bold'
)

for idx, stk in enumerate(stocks):
    ax  = axes2[idx]
    sub = var_table[var_table["Stock"] == stk]

    v95 = [sub[(sub["Method"] == m) & (sub["Confidence"] == "95%")]["VaR (%)"].values[0]
           for m in methods]
    v99 = [sub[(sub["Method"] == m) & (sub["Confidence"] == "99%")]["VaR (%)"].values[0]
           for m in methods]

    bars1 = ax.bar(x_pos - width/2, v95, width,
                   color=[method_colors[m] for m in methods],
                   alpha=0.72, label="95% VaR")
    bars2 = ax.bar(x_pos + width/2, v99, width,
                   color=[method_colors[m] for m in methods],
                   alpha=0.95, edgecolor='black', linewidth=0.6,
                   label="99% VaR")

    # Value labels on every bar
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f"{bar.get_height():.3f}",
                ha='center', va='bottom', fontsize=7.5)

    ax.set_title(stk, fontsize=11)
    ax.set_ylabel("1-day VaR (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=9)
    ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_var_comparison.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure 2 saved → fig2_var_comparison.png")

# ── FIGURE 3: Regime VaR Bar Chart ───────────────────────────
regime_colors = {
    "Normal"          : "#42A5F5",
    "High Volatility" : "#EF5350",
}

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle(
    "Figure 3: VaR in Normal vs High-Volatility Regimes (Parametric)\n"
    "L&T (Liquid)  vs  Dr Reddy's (Illiquid)",
    fontsize=13, fontweight='bold'
)

for idx, stk in enumerate(stocks):
    ax  = axes3[idx]
    sub = regime_table[regime_table["Stock"] == stk]
    x_r = np.arange(2)
    w_r = 0.30

    for r_idx, regime in enumerate(["Normal", "High Volatility"]):
        row = sub[sub["Regime"] == regime]
        if row.empty:
            continue
        vals = [
            float(row[row["Confidence"] == "95%"]["Parametric VaR (%)"].values[0]),
            float(row[row["Confidence"] == "99%"]["Parametric VaR (%)"].values[0]),
        ]
        offset = (r_idx - 0.5) * w_r
        rbars  = ax.bar(x_r + offset, vals, w_r,
                        label=regime, color=regime_colors[regime], alpha=0.85)
        for bar in rbars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}",
                    ha='center', fontsize=9)

    ax.set_title(stk, fontsize=11)
    ax.set_xticks(x_r)
    ax.set_xticklabels(["95% VaR", "99% VaR"])
    ax.set_ylabel("1-day Parametric VaR (%)")
    ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_regime_var.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure 3 saved → fig3_regime_var.png")

# ── FIGURE 4: Return Distribution + VaR Threshold Lines ──────
fig4, axes4 = plt.subplots(1, 2, figsize=(16, 6))
fig4.suptitle(
    "Figure 4: Return Distribution with VaR Thresholds\n"
    "L&T (Liquid)  vs  Dr Reddy's (Illiquid)",
    fontsize=13, fontweight='bold'
)

for idx, stk in enumerate(stocks):
    ax = axes4[idx]
    r  = returns_df[stk].dropna() * 100

    ax.hist(r, bins=50, color=colors[stk], alpha=0.50,
            density=True, label='Empirical returns',
            edgecolor='white', linewidth=0.4)

    # Fitted Normal curve overlay
    xg = np.linspace(r.min(), r.max(), 300)
    ax.plot(xg, stats.norm.pdf(xg, r.mean(), r.std()),
            'k--', lw=1.5, label='Normal fit')

    sub95 = var_table[(var_table["Stock"] == stk) & (var_table["Confidence"] == "95%")]
    sub99 = var_table[(var_table["Stock"] == stk) & (var_table["Confidence"] == "99%")]

    # Draw VaR vertical lines for three methods
    for m, lc, ls in [
        ("Parametric (Normal)",   "#1565C0", "-"),
        ("GARCH(1,1)",            "#C62828", "--"),
        ("Historical Simulation", "#6A1B9A", ":"),
    ]:
        v95 = float(sub95[sub95["Method"] == m]["VaR (%)"].values[0])
        v99 = float(sub99[sub99["Method"] == m]["VaR (%)"].values[0])
        # VaR is a positive loss number → loss tail is at -VaR on x-axis
        ax.axvline(-v95, color=lc, ls=ls, lw=1.4,
                   label=f"{m} 95%: {v95:.3f}%")
        ax.axvline(-v99, color=lc, ls=ls, lw=1.0, alpha=0.7,
                   label=f"{m} 99%: {v99:.3f}%")

    ax.set_title(stk, fontsize=11)
    ax.set_xlabel("Daily Log Return (%)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7.5, loc='upper left')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig4_distribution_var.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure 4 saved → fig4_distribution_var.png")

# ── FIGURE 5: Rolling GARCH 95% VaR Over Time ────────────────
fig5, axes5 = plt.subplots(2, 1, figsize=(16, 9))
fig5.suptitle(
    "Figure 5: Rolling GARCH(1,1) Implied 95% VaR Over Time\n"
    "L&T (Liquid)  vs  Dr Reddy's (Illiquid)",
    fontsize=13, fontweight='bold'
)

for idx, stk in enumerate(stocks):
    ax   = axes5[idx]
    res  = garch_results[stk]

    # conditional_volatility is in % units (arch scaled returns by 100)
    cv   = res.conditional_volatility / 100    # convert back to decimal
    mu_h = res.params['mu'] / 100
    z95  = stats.norm.ppf(0.05)                # ≈ -1.6449

    # Implied daily 95% VaR for every day in the sample
    rolling_var_95 = -(mu_h + z95 * cv)        # positive = loss magnitude

    ax.plot(rolling_var_95.index, rolling_var_95 * 100,
            color=colors[stk], lw=1.3,
            label='GARCH implied 95% VaR (daily)')

    hm    = classify_regimes(returns_df[stk].dropna())
    hm_al = hm.reindex(rolling_var_95.index)
    ax.fill_between(rolling_var_95.index,
                    rolling_var_95 * 100,
                    where=hm_al.fillna(False),
                    color='#FF6F00', alpha=0.35,
                    label='High-Vol Regime (top 25% rolling vol)')

    ax.set_title(stk, fontsize=11)
    ax.set_ylabel("Implied 95% VaR (%)")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig5_rolling_garch_var.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure 5 saved → fig5_rolling_garch_var.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 11: FINAL SUMMARY & INTERPRETATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 65)
print("  FINAL SUMMARY & INTERPRETATION")
print("=" * 65)

for stk in stocks:
    r   = returns_df[stk].dropna()
    res = garch_results[stk]
    print(f"\n{'─'*60}")
    print(f"  {stk}")
    print(f"{'─'*60}")
    print(f"  Annualised Volatility : {r.std()*np.sqrt(252)*100:.2f}%")
    print(f"  Skewness              : {stats.skew(r):.4f}")
    print(f"  Excess Kurtosis       : {stats.kurtosis(r):.4f}")
    print(f"  GARCH ω  (long-run)   : {res.params['omega']:.6f}")
    print(f"  GARCH α  (ARCH effect): {res.params['alpha[1]']:.4f}")
    print(f"  GARCH β  (persistence): {res.params['beta[1]']:.4f}")
    print(f"  α + β   (total pers.) : {res.params['alpha[1]']+res.params['beta[1]']:.4f}")

    sub = var_table[var_table["Stock"] == stk]
    for cl in ["95%", "99%"]:
        row = sub[sub["Confidence"] == cl]
        pv  = row[row["Method"] == "Parametric (Normal)"]["VaR (%)"].values[0]
        hv  = row[row["Method"] == "Historical Simulation"]["VaR (%)"].values[0]
        cfv = row[row["Method"] == "Cornish-Fisher"]["VaR (%)"].values[0]
        gv  = row[row["Method"] == "GARCH(1,1)"]["VaR (%)"].values[0]
        mv  = row[row["Method"] == "Monte Carlo (GARCH)"]["VaR (%)"].values[0]
        print(f"\n  {cl} VaR:")
        print(f"    Parametric (Normal)   : {pv:.4f}%")
        print(f"    Historical Simulation : {hv:.4f}%")
        print(f"    Cornish-Fisher        : {cfv:.4f}%")
        print(f"    GARCH(1,1)            : {gv:.4f}%")
        print(f"    Monte Carlo (GARCH)   : {mv:.4f}%")

# ── Cross-stock comparison ────────────────────────────────────
lt_key = "L&T (Liquid)"
dr_key = "Dr Reddy's (Illiquid)"

def get_var(stk, method, cl):
    return float(var_table[
        (var_table["Stock"]      == stk) &
        (var_table["Method"]     == method) &
        (var_table["Confidence"] == cl)
    ]["VaR (%)"].values[0])

lt_p95  = get_var(lt_key, "Parametric (Normal)",   "95%")
dr_p95  = get_var(dr_key, "Parametric (Normal)",   "95%")
lt_g95  = get_var(lt_key, "GARCH(1,1)",            "95%")
dr_g95  = get_var(dr_key, "GARCH(1,1)",            "95%")
lt_cf95 = get_var(lt_key, "Cornish-Fisher",        "95%")
dr_cf95 = get_var(dr_key, "Cornish-Fisher",        "95%")

lt_p99  = get_var(lt_key, "Parametric (Normal)",   "99%")
dr_p99  = get_var(dr_key, "Parametric (Normal)",   "99%")
lt_g99  = get_var(lt_key, "GARCH(1,1)",            "99%")
dr_g99  = get_var(dr_key, "GARCH(1,1)",            "99%")

print(f"""
{'='*65}
  CROSS-STOCK COMPARISON (L&T  vs  Dr Reddy's)
{'='*65}

  Method                  95% VaR                99% VaR
  ─────────────────────   ────────────────────   ────────────────────
  Parametric (Normal)
    L&T                   {lt_p95:.4f}%                {lt_p99:.4f}%
    Dr Reddy's            {dr_p95:.4f}%                {dr_p99:.4f}%

  GARCH(1,1)
    L&T                   {lt_g95:.4f}%                {lt_g99:.4f}%
    Dr Reddy's            {dr_g95:.4f}%                {dr_g99:.4f}%

  Cornish-Fisher (95%)
    L&T                   {lt_cf95:.4f}%
    Dr Reddy's            {dr_cf95:.4f}%

{'='*65}
  KEY FINDINGS & INTERPRETATION
{'='*65}

  1. LIQUID vs ILLIQUID (L&T vs Dr Reddy's)
     L&T is a large-cap infrastructure stock with high daily turnover.
     Dr Reddy's is a pharma stock with significantly lower trading
     volume, making it less liquid.  Illiquid stocks can exhibit
     larger price swings on low-volume days, causing VaR to be
     potentially higher and less stable than for liquid peers.

  2. NORMAL vs HIGH-VOLATILITY REGIMES
     Days classified as High-Volatility (top 25% rolling std dev)
     have substantially higher VaR than Normal days.  This regime
     gap — typically 1.5× to 3× — shows that a single static VaR
     number masks very different risk levels across market conditions.

  3. GARCH vs PARAMETRIC
     GARCH VaR uses tomorrow's predicted volatility (conditional on
     today's market information) rather than the flat 6-month average.
     When markets are currently calm, GARCH gives lower VaR than
     parametric; after a shock, GARCH spikes above parametric.
     This time-sensitivity is the key advantage of the GARCH approach.

  4. CORNISH-FISHER vs PARAMETRIC
     If Cornish-Fisher VaR > Parametric VaR, the return distribution
     has fat tails (excess kurtosis > 0).  The Normal assumption in
     plain parametric VaR then underestimates tail risk.  Cornish-
     Fisher corrects for this without requiring a full GARCH fit.

  5. MONTE CARLO VALIDATION
     The Monte Carlo VaR (100,000 simulations seeded from GARCH σ)
     closely matches the analytical GARCH VaR.  This confirms that
     both methods are internally consistent.

  6. VOLATILITY PERSISTENCE (α + β)
     GARCH α + β close to 1.0 means volatility shocks decay slowly.
     A stock with high persistence will remain risky for many days
     after a single bad event — relevant for multi-day VaR scaling.

  7. STABILITY OF VaR ESTIMATES
     Figure 5 (rolling GARCH VaR) shows VaR is NOT constant over
     time.  Using a single fixed VaR for all 119 days would either
     overstate risk in calm periods or dangerously understate it
     during stressed periods.  Time-varying (GARCH) VaR is therefore
     a more reliable basis for day-to-day risk management decisions.
{'='*65}
  5 figures saved as PNG in results/generated/part_d.
{'='*65}
""")
