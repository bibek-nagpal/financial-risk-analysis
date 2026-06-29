# -*- coding: utf-8 -*-
"""Greeks, portfolio construction, and hedging analysis for the FRAM project.

This script expects option-pricing objects from the earlier FRAM workflow to be
available in the session. It writes generated tables and interpretation notes
to ``results/generated/part_c``.
"""

import pandas as pd
import numpy as np
import inspect
from pathlib import Path

# Repository-local generated outputs
OUTPUT_DIR = Path("results/generated/part_c")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


pd.set_option('display.float_format', '{:.6f}'.format)

print("\n" + "=" * 70)
print("PART C: GREEKS, PORTFOLIO CONSTRUCTION & HEDGING")
print("=" * 70)

# ------------------------------------------------------------
# 0. SANITY CHECKS: ensure Part A / Part B objects exist
# ------------------------------------------------------------
required_vars = [
    "data", "STOCKS", "option_grid", "expiry_map",
    "RISK_FREE", "implied_vol", "bsm_price", "bsm_greeks"
]

missing = [v for v in required_vars if v not in globals()]
if missing:
    raise RuntimeError(
        f"Part C requires Part A + Part B to run first. Missing: {missing}"
    )

if "LOT_SIZE" not in globals():
    raise RuntimeError(
        "LOT_SIZE not found in globals(). Part B must define lot sizes before Part C runs."
    )

# ------------------------------------------------------------
# 0A. COMPATIBILITY WRAPPERS
# ------------------------------------------------------------
# Handles both possible merged-code signatures:
#   New: bsm_price(S, K, T, r, sigma, option_type)
#   Old: bsm_price(S, K, T, r, σ, opt_type)

def _safe_signature_param_names(func):
    try:
        return list(inspect.signature(func).parameters.keys())
    except Exception:
        return []

def call_bsm_price(S, K, T, r, sigma, option_type):
    param_names = _safe_signature_param_names(bsm_price)

    if "sigma" in param_names or "option_type" in param_names:
        try:
            return bsm_price(
                S=S, K=K, T=T, r=r,
                sigma=sigma,
                option_type=option_type
            )
        except TypeError:
            pass

    if "σ" in param_names or "opt_type" in param_names:
        try:
            return bsm_price(
                S=S, K=K, T=T, r=r,
                σ=sigma,
                opt_type=option_type
            )
        except TypeError:
            pass

    return bsm_price(S, K, T, r, sigma, option_type)

def call_bsm_greeks(S, K, T, r, sigma, option_type):
    param_names = _safe_signature_param_names(bsm_greeks)

    if "sigma" in param_names or "option_type" in param_names:
        try:
            return bsm_greeks(
                S=S, K=K, T=T, r=r,
                sigma=sigma,
                option_type=option_type
            )
        except TypeError:
            pass

    if "σ" in param_names or "opt_type" in param_names:
        try:
            return bsm_greeks(
                S=S, K=K, T=T, r=r,
                σ=sigma,
                opt_type=option_type
            )
        except TypeError:
            pass

    return bsm_greeks(S, K, T, r, sigma, option_type)

def call_implied_vol(mkt_price, S, K, T, r, option_type):
    param_names = _safe_signature_param_names(implied_vol)

    try:
        if "option_type" in param_names:
            return implied_vol(
                mkt_price=mkt_price,
                S=S,
                K=K,
                T=T,
                r=r,
                option_type=option_type
            )
    except TypeError:
        pass

    try:
        if "opt_type" in param_names:
            return implied_vol(
                mkt_price=mkt_price,
                S=S,
                K=K,
                T=T,
                r=r,
                opt_type=option_type
            )
    except TypeError:
        pass

    return implied_vol(mkt_price, S, K, T, r, option_type)

print("\nDetected signatures:")
print("bsm_price   :", _safe_signature_param_names(bsm_price))
print("bsm_greeks  :", _safe_signature_param_names(bsm_greeks))
print("implied_vol :", _safe_signature_param_names(implied_vol))

# ------------------------------------------------------------
# 1. LIQUIDITY-BASED HEDGE FACTOR (LAMBDA)
# ------------------------------------------------------------
liquidity_rows = []

for ticker, name in STOCKS.items():
    df_liq = data[ticker].copy()

    if "TurnoverRatio_20d" not in df_liq.columns:
        raise RuntimeError(
            f"TurnoverRatio_20d not found for {ticker}. "
            "Part A must run successfully before Part C."
        )

    mean_turnover_ratio_20d = df_liq["TurnoverRatio_20d"].dropna().mean()

    liquidity_rows.append({
        "ticker": ticker,
        "stock": name,
        "mean_turnover_ratio_20d": mean_turnover_ratio_20d
    })

liquidity_df = pd.DataFrame(liquidity_rows)

if liquidity_df["mean_turnover_ratio_20d"].isna().all():
    raise RuntimeError("All TurnoverRatio_20d means are NaN. Check Part A outputs.")

max_turnover_ratio = liquidity_df["mean_turnover_ratio_20d"].max()

if pd.isna(max_turnover_ratio) or max_turnover_ratio <= 0:
    raise RuntimeError("Invalid max turnover ratio computed from Part A.")

liquidity_df["lambda_raw"] = (
    liquidity_df["mean_turnover_ratio_20d"] / max_turnover_ratio
)

liquidity_df["lambda"] = liquidity_df["lambda_raw"].clip(lower=0.0, upper=1.0)
lambda_map = dict(zip(liquidity_df["ticker"], liquidity_df["lambda"]))

print("\nLiquidity-based hedge factors (lambda):")
print(liquidity_df.round(6).to_string(index=False))

# ------------------------------------------------------------
# 2. FINAL PORTFOLIO STRATEGIES
# ------------------------------------------------------------
strategy_spec = {
    "LT.NS": [
        {"target_days": 60, "label": "ATM Call", "qty":  1},
        {"target_days": 30, "label": "OTM Call", "qty": -1},
        {"target_days": 30, "label": "OTM Put",  "qty":  1},
    ],
    "DRREDDY.NS": [
        {"target_days": 30, "label": "ATM Call", "qty":  1},
        {"target_days": 30, "label": "OTM Call", "qty": -1},
        {"target_days": 30, "label": "OTM Put",  "qty":  1},
    ],
}

# ------------------------------------------------------------
# 3. HELPER: pricing_df fallback
# ------------------------------------------------------------
def get_market_price_from_pricing_df(ticker, target_days, label):
    """
    Fallback lookup from pricing_df if option_grid item's mkt_ltp is missing.
    Assumes pricing_df was created in Part B.
    """
    if "pricing_df" not in globals():
        return None

    stock_name = STOCKS[ticker]
    maturity_label = f"~{target_days}d"

    candidate_cols = list(pricing_df.columns)

    stock_col = "Stock" if "Stock" in candidate_cols else None
    maturity_col = "Maturity" if "Maturity" in candidate_cols else None
    label_col = "Option Label" if "Option Label" in candidate_cols else None
    price_col = "Mkt Price (₹)" if "Mkt Price (₹)" in candidate_cols else None

    if None in [stock_col, maturity_col, label_col, price_col]:
        return None

    rows = pricing_df[
        (pricing_df[stock_col] == stock_name) &
        (pricing_df[maturity_col] == maturity_label) &
        (pricing_df[label_col] == label)
    ]

    if len(rows) == 0:
        return None

    val = rows.iloc[0][price_col]
    return float(val) if pd.notna(val) else None


# ------------------------------------------------------------
# 4. ALL SELECTED OPTIONS GREEKS TABLE  <-- NEW
# ------------------------------------------------------------
# Required by problem statement:
# "Compute option Greeks: Delta, Gamma, and Vega for all selected options."

all_option_rows = []

for ticker, maturity_dict in option_grid.items():
    if ticker not in STOCKS:
        continue

    for td, option_list in maturity_dict.items():
        for opt in option_list:
            label = opt["label"]
            market_price = opt.get("mkt_ltp", None)

            if market_price is None or pd.isna(market_price) or market_price <= 0:
                market_price = get_market_price_from_pricing_df(ticker, td, label)

            if market_price is None or pd.isna(market_price) or market_price <= 0:
                raise RuntimeError(
                    f"Market price missing for selected option: {ticker}, {label}, ~{td}d."
                )

            S = float(opt["S"])
            K = float(opt["strike"])
            T_use = float(opt["T"])
            opt_type = opt["opt_type"]

            sigma_iv = call_implied_vol(
                mkt_price=float(market_price),
                S=S,
                K=K,
                T=T_use,
                r=RISK_FREE,
                option_type=opt_type
            )

            if pd.isna(sigma_iv) or sigma_iv <= 0:
                raise RuntimeError(
                    f"Implied volatility could not be solved for selected option: "
                    f"{ticker}, {label}, ~{td}d."
                )

            greeks = call_bsm_greeks(
                S=S,
                K=K,
                T=T_use,
                r=RISK_FREE,
                sigma=float(sigma_iv),
                option_type=opt_type
            )

            all_option_rows.append({
                "ticker": ticker,
                "stock": STOCKS[ticker],
                "target_days": int(td),
                "expiry": opt["expiry"],
                "option_label": label,
                "option_type": opt_type,
                "spot": S,
                "strike": K,
                "T": T_use,
                "market_price": float(market_price),
                "sigma_iv": float(sigma_iv),
                "delta": float(greeks["delta"]),
                "gamma": float(greeks["gamma"]),
                "vega": float(greeks["vega"]),
            })

all_options_greeks_df = pd.DataFrame(all_option_rows)

num_cols = [
    "spot", "strike", "T", "market_price", "sigma_iv",
    "delta", "gamma", "vega"
]
for col in num_cols:
    all_options_greeks_df[col] = pd.to_numeric(all_options_greeks_df[col], errors="coerce")

for col in ["T", "sigma_iv", "delta", "gamma", "vega"]:
    all_options_greeks_df[col] = all_options_greeks_df[col].round(6)

all_options_greeks_df = all_options_greeks_df.sort_values(
    by=["ticker", "target_days", "option_label"]
).reset_index(drop=True)

print("\nAll selected options Greeks:")
print(all_options_greeks_df.to_string(index=False))

# ------------------------------------------------------------
# 5. BUILD PORTFOLIO DIRECTLY FROM PART B VARIABLES
# ------------------------------------------------------------
portfolio_rows = []

for ticker, spec_list in strategy_spec.items():
    if ticker not in option_grid:
        raise RuntimeError(f"{ticker} not found in option_grid.")

    if ticker not in LOT_SIZE:
        raise RuntimeError(f"{ticker} not found in LOT_SIZE.")

    for spec in spec_list:
        td = spec["target_days"]
        label = spec["label"]
        qty = spec["qty"]

        if td not in option_grid[ticker]:
            raise RuntimeError(f"{ticker} has no option_grid entry for {td} days.")

        candidates = option_grid[ticker][td]
        matched = [o for o in candidates if o["label"] == label]

        if not matched:
            raise RuntimeError(
                f"Could not find option {label} for {ticker} at ~{td}d in option_grid."
            )

        opt = matched[0]

        market_price = opt.get("mkt_ltp", None)

        if market_price is None or pd.isna(market_price) or market_price <= 0:
            market_price = get_market_price_from_pricing_df(ticker, td, label)

        if market_price is None or pd.isna(market_price) or market_price <= 0:
            raise RuntimeError(
                f"Market price missing for {ticker}, {label}, ~{td}d. "
                "Part B must fetch real NSE prices or a valid fallback."
            )

        S = float(opt["S"])
        K = float(opt["strike"])
        T_use = float(opt["T"])
        opt_type = opt["opt_type"]

        sigma_iv = call_implied_vol(
            mkt_price=float(market_price),
            S=S,
            K=K,
            T=T_use,
            r=RISK_FREE,
            option_type=opt_type
        )

        if pd.isna(sigma_iv) or sigma_iv <= 0:
            raise RuntimeError(
                f"Implied volatility could not be solved for {ticker}, {label}, ~{td}d."
            )

        greeks = call_bsm_greeks(
            S=S,
            K=K,
            T=T_use,
            r=RISK_FREE,
            sigma=float(sigma_iv),
            option_type=opt_type
        )

        portfolio_rows.append({
            "ticker": ticker,
            "stock": STOCKS[ticker],
            "liquidity_class": "Liquid" if lambda_map[ticker] >= 0.999 else "Illiquid",
            "strategy_type": "Mixed Maturity" if ticker == "LT.NS" else "Single Maturity",
            "target_days": td,
            "expiry": opt["expiry"],
            "T": T_use,
            "option_label": label,
            "option_type": opt_type,
            "position": "Long" if qty > 0 else "Short",
            "qty": qty,
            "contracts": abs(qty),
            "lot_size": LOT_SIZE[ticker],
            "spot": S,
            "strike": K,
            "market_price": float(market_price),
            "sigma_iv": float(sigma_iv),
            "delta": float(greeks["delta"]),
            "gamma": float(greeks["gamma"]),
            "vega": float(greeks["vega"]),
        })

portfolio_df = pd.DataFrame(portfolio_rows)

for col in ["T", "sigma_iv", "delta", "gamma", "vega", "market_price", "spot", "strike"]:
    portfolio_df[col] = pd.to_numeric(portfolio_df[col], errors="coerce")

for col in ["T", "sigma_iv", "delta", "gamma", "vega"]:
    portfolio_df[col] = portfolio_df[col].round(6)

portfolio_df["initial_position_value"] = (
    portfolio_df["qty"] * portfolio_df["lot_size"] * portfolio_df["market_price"]
).round(2)

print("\nPortfolio composition:")
print(portfolio_df.to_string(index=False))

# ------------------------------------------------------------
# 6. AGGREGATE PORTFOLIO GREEKS
# ------------------------------------------------------------
portfolio_df["weighted_delta"] = portfolio_df["qty"] * portfolio_df["lot_size"] * portfolio_df["delta"]
portfolio_df["weighted_gamma"] = portfolio_df["qty"] * portfolio_df["lot_size"] * portfolio_df["gamma"]
portfolio_df["weighted_vega"]  = portfolio_df["qty"] * portfolio_df["lot_size"] * portfolio_df["vega"]

portfolio_greeks_df = (
    portfolio_df.groupby(["ticker", "stock", "liquidity_class", "strategy_type"], as_index=False)
    .agg(
        spot=("spot", "first"),
        initial_portfolio_value=("initial_position_value", "sum"),
        portfolio_delta=("weighted_delta", "sum"),
        portfolio_gamma=("weighted_gamma", "sum"),
        portfolio_vega=("weighted_vega", "sum"),
    )
)

for col in ["portfolio_delta", "portfolio_gamma", "portfolio_vega"]:
    portfolio_greeks_df[col] = portfolio_greeks_df[col].round(6)

print("\nAggregate portfolio Greeks:")
print(portfolio_greeks_df.to_string(index=False))

# ------------------------------------------------------------
# 7. DELTA HEDGE USING LIQUIDITY-ADJUSTED LAMBDA
# ------------------------------------------------------------
hedge_rows = []

for _, row in portfolio_greeks_df.iterrows():
    ticker = row["ticker"]
    lam = float(lambda_map[ticker])

    full_hedge_shares = -row["portfolio_delta"]
    adjusted_hedge_shares = int(round(full_hedge_shares * lam))

    hedge_rows.append({
        "ticker": ticker,
        "stock": row["stock"],
        "liquidity_class": row["liquidity_class"],
        "strategy_type": row["strategy_type"],
        "lambda": round(lam, 6),
        "spot": round(float(row["spot"]), 2),
        "initial_portfolio_value": round(float(row["initial_portfolio_value"]), 2),
        "portfolio_delta_before_hedge": round(float(row["portfolio_delta"]), 6),
        "portfolio_gamma": round(float(row["portfolio_gamma"]), 6),
        "portfolio_vega": round(float(row["portfolio_vega"]), 6),
        "full_hedge_shares": round(float(full_hedge_shares), 6),
        "actual_hedge_shares": adjusted_hedge_shares,
        "portfolio_delta_after_hedge": round(float(row["portfolio_delta"]) + adjusted_hedge_shares, 6),
    })

hedge_df = pd.DataFrame(hedge_rows)

print("\nHedge details:")
print(hedge_df.to_string(index=False))

# ------------------------------------------------------------
# 8. SCENARIO ANALYSIS
# ------------------------------------------------------------
price_shocks = [-0.02, -0.01, 0.01, 0.02]
vol_shocks = [-0.20, 0.20]

scenario_rows = []

initial_value_map = (
    portfolio_df.groupby("ticker")["initial_position_value"].sum().to_dict()
)

hedge_lookup = hedge_df.set_index("ticker").to_dict(orient="index")

# ---- Price shock scenarios ----
for shock in price_shocks:
    for ticker in portfolio_df["ticker"].unique():
        sub = portfolio_df[portfolio_df["ticker"] == ticker].copy()
        S0 = float(sub["spot"].iloc[0])
        S1 = float(S0 * (1 + shock))

        sub["new_option_price"] = sub.apply(
            lambda r: call_bsm_price(
                S=S1,
                K=float(r["strike"]),
                T=float(r["T"]),
                r=RISK_FREE,
                sigma=float(r["sigma_iv"]),
                option_type=r["option_type"]
            ),
            axis=1
        )

        scenario_option_value = (
            sub["qty"] * sub["lot_size"] * sub["new_option_price"]
        ).sum()

        initial_value = float(initial_value_map[ticker])
        unhedged_pnl = float(scenario_option_value - initial_value)

        hedge_shares = float(hedge_lookup[ticker]["actual_hedge_shares"])
        hedge_pnl = float(hedge_shares * (S1 - S0))
        hedged_pnl = float(unhedged_pnl + hedge_pnl)

        scenario_rows.append({
            "ticker": ticker,
            "stock": STOCKS[ticker],
            "scenario_type": "Price Shock",
            "scenario": f"{shock:+.0%}",
            "spot_initial": round(S0, 2),
            "spot_scenario": round(S1, 2),
            "unhedged_pnl": round(unhedged_pnl, 2),
            "hedge_pnl": round(hedge_pnl, 2),
            "hedged_pnl": round(hedged_pnl, 2),
        })

# ---- Volatility shock scenarios ----
for shock in vol_shocks:
    for ticker in portfolio_df["ticker"].unique():
        sub = portfolio_df[portfolio_df["ticker"] == ticker].copy()
        S0 = float(sub["spot"].iloc[0])

        sub["sigma_scenario"] = sub["sigma_iv"] * (1 + shock)
        sub["sigma_scenario"] = sub["sigma_scenario"].clip(lower=1e-6)

        sub["new_option_price"] = sub.apply(
            lambda r: call_bsm_price(
                S=S0,
                K=float(r["strike"]),
                T=float(r["T"]),
                r=RISK_FREE,
                sigma=float(r["sigma_scenario"]),
                option_type=r["option_type"]
            ),
            axis=1
        )

        scenario_option_value = (
            sub["qty"] * sub["lot_size"] * sub["new_option_price"]
        ).sum()

        initial_value = float(initial_value_map[ticker])
        unhedged_pnl = float(scenario_option_value - initial_value)

        hedge_pnl = 0.0
        hedged_pnl = float(unhedged_pnl)

        scenario_rows.append({
            "ticker": ticker,
            "stock": STOCKS[ticker],
            "scenario_type": "Volatility Shock",
            "scenario": f"{shock:+.0%}",
            "spot_initial": round(S0, 2),
            "spot_scenario": round(S0, 2),
            "unhedged_pnl": round(unhedged_pnl, 2),
            "hedge_pnl": round(hedge_pnl, 2),
            "hedged_pnl": round(hedged_pnl, 2),
        })

scenario_df = pd.DataFrame(scenario_rows)

print("\nDetailed scenario PnL:")
print(scenario_df.to_string(index=False))

# ------------------------------------------------------------
# 9. SUMMARIES
# ------------------------------------------------------------
price_summary = (
    scenario_df[scenario_df["scenario_type"] == "Price Shock"]
    .pivot_table(
        index="scenario",
        columns="stock",
        values=["unhedged_pnl", "hedged_pnl"],
        aggfunc="first"
    )
)

vol_summary = (
    scenario_df[scenario_df["scenario_type"] == "Volatility Shock"]
    .pivot_table(
        index="scenario",
        columns="stock",
        values=["unhedged_pnl", "hedged_pnl"],
        aggfunc="first"
    )
)

print("\nPrice shock summary:")
print(price_summary)

print("\nVolatility shock summary:")
print(vol_summary)

# ------------------------------------------------------------
# 10. INTERPRETATION BLOCKS  <-- NEW
# ------------------------------------------------------------
# (a) Liquidity-adjusted hedging interpretation
liquidity_lines = []
for _, row in hedge_df.iterrows():
    stock = row["stock"]
    lam = float(row["lambda"])
    full_h = float(row["full_hedge_shares"])
    actual_h = int(row["actual_hedge_shares"])
    resid = float(row["portfolio_delta_after_hedge"])

    if lam < 0.999:
        liquidity_lines.append(
            f"{stock}: lambda = {lam:.2f}, so the hedge is scaled down from "
            f"{full_h:.2f} shares to {actual_h} shares, leaving residual delta "
            f"of {resid:.2f}. Lower liquidity reduces hedge effectiveness because "
            f"the portfolio cannot be fully neutralized without trading more stock."
        )
    else:
        liquidity_lines.append(
            f"{stock}: lambda = {lam:.2f}, so the position is close to fully hedgeable. "
            f"The hedge is adjusted from {full_h:.2f} shares to {actual_h} shares, "
            f"leaving residual delta of {resid:.2f}."
        )

liquidity_interpretation = "\n".join(liquidity_lines)

print("\nLiquidity interpretation:")
print(liquidity_interpretation)

# (b) Hedging effectiveness interpretation
hedge_effect_rows = []

for stock in scenario_df["stock"].unique():
    sub = scenario_df[
        (scenario_df["stock"] == stock) &
        (scenario_df["scenario_type"] == "Price Shock")
    ].copy()

    avg_abs_unhedged = np.abs(sub["unhedged_pnl"]).mean()
    avg_abs_hedged = np.abs(sub["hedged_pnl"]).mean()

    if avg_abs_unhedged > 0:
        reduction_pct = 100.0 * (avg_abs_unhedged - avg_abs_hedged) / avg_abs_unhedged
    else:
        reduction_pct = np.nan

    hedge_effect_rows.append({
        "stock": stock,
        "avg_abs_unhedged_price_pnl": round(float(avg_abs_unhedged), 2),
        "avg_abs_hedged_price_pnl": round(float(avg_abs_hedged), 2),
        "hedge_effectiveness_pct": round(float(reduction_pct), 2)
    })

hedge_effectiveness_df = pd.DataFrame(hedge_effect_rows)

print("\nHedging effectiveness summary (price shocks only):")
print(hedge_effectiveness_df.to_string(index=False))

effect_lines = []
for _, row in hedge_effectiveness_df.iterrows():
    stock = row["stock"]
    eff = float(row["hedge_effectiveness_pct"])
    effect_lines.append(
        f"{stock}: delta hedging reduces average absolute price-shock PnL "
        f"by {eff:.2f}%."
    )

effect_lines.append(
    "Across the volatility-shock scenarios, hedged and unhedged PnL are identical "
    "because the hedge uses only the underlying stock. A stock hedge offsets delta "
    "risk from spot moves, but it does not neutralize vega risk from volatility changes."
)

hedging_effectiveness_interpretation = "\n".join(effect_lines)

print("\nInterpretation of hedging effectiveness:")
print(hedging_effectiveness_interpretation)

# Optional: combine both interpretation blocks into one text file
interpretation_text = (
    "PART C INTERPRETATION\n"
    + "=" * 60 + "\n\n"
    + "1. Liquidity-Adjusted Hedging\n"
    + liquidity_interpretation + "\n\n"
    + "2. Hedging Effectiveness\n"
    + hedging_effectiveness_interpretation + "\n"
)

with open(OUTPUT_DIR / "Part_C_Interpretation.txt", "w", encoding="utf-8") as f:
    f.write(interpretation_text)

# ------------------------------------------------------------
# 11. SAVE FILES
# ------------------------------------------------------------
all_options_greeks_df.to_csv(OUTPUT_DIR / "Part_C_All_Selected_Options_Greeks.csv", index=False)
portfolio_df.to_csv(OUTPUT_DIR / "Part_C_Portfolio_Composition.csv", index=False)
portfolio_greeks_df.to_csv(OUTPUT_DIR / "Part_C_Portfolio_Greeks.csv", index=False)
hedge_df.to_csv(OUTPUT_DIR / "Part_C_Hedge_Details.csv", index=False)
scenario_df.to_csv(OUTPUT_DIR / "Part_C_PnL_Scenarios_Detailed.csv", index=False)
price_summary.to_csv(OUTPUT_DIR / "Part_C_Price_Shock_Summary.csv")
vol_summary.to_csv(OUTPUT_DIR / "Part_C_Vol_Shock_Summary.csv")
liquidity_df.to_csv(OUTPUT_DIR / "Part_C_Liquidity_Lambda_Table.csv", index=False)
hedge_effectiveness_df.to_csv(OUTPUT_DIR / "Part_C_Hedging_Effectiveness_Summary.csv", index=False)

print("\n" + "=" * 70)
print("PART C COMPLETE")
print("=" * 70)
print("""
FILES SAVED:
  Part_C_All_Selected_Options_Greeks.csv
  Part_C_Portfolio_Composition.csv
  Part_C_Portfolio_Greeks.csv
  Part_C_Hedge_Details.csv
  Part_C_PnL_Scenarios_Detailed.csv
  Part_C_Price_Shock_Summary.csv
  Part_C_Vol_Shock_Summary.csv
  Part_C_Liquidity_Lambda_Table.csv
  Part_C_Hedging_Effectiveness_Summary.csv
  Part_C_Interpretation.txt
""")
