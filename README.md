# Financial Risk Analysis and Management

A Python implementation of quantitative methods for market-liquidity analysis, option pricing, Greeks-based portfolio hedging, and Value at Risk (VaR) / stress-risk analysis.

The repository contains source scripts, representative outputs, interpretation notes, and the final project report.

## Project scope

The work is organized into four parts:

1. **Market data, returns, and liquidity analysis**  
   Processes market data, computes returns, rolling volatility, turnover ratios, Amihud illiquidity measures, return distributions, and liquidity-comparison statistics.

2. **Option pricing and implied-volatility analysis**  
   Implements option-pricing workflows, implied-volatility calculations, volatility sensitivity analysis, price comparisons, and implied-volatility smile visualization.

3. **Greeks, portfolio construction, and hedging**  
   Constructs an options portfolio, recomputes and aggregates Greeks, analyzes hedge details, evaluates hedging effectiveness, and studies P&L behavior under price and volatility shocks.

4. **VaR and stress-risk analysis**  
   Studies risk behavior and stress scenarios for liquid and relatively illiquid securities.

## Repository structure

```text
financial-risk-analysis/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── part_a_market_liquidity_analysis.py
│   ├── part_b_option_pricing_iv_analysis.py
│   ├── part_c_greeks_portfolio_hedging.py
│   └── part_d_var_stress_analysis.py
├── results/
│   ├── figures/       # representative plots
│   ├── tables/        # summary tables
│   └── notes/         # interpretation notes
└── report/
    └── Financial_Risk_Analysis_Report.pdf
```

## Methods and tools

The project uses Python for quantitative finance analysis and visualization. Major libraries include:

- `numpy` and `pandas` for numerical and tabular computation
- `matplotlib` and `seaborn` for plotting
- `scipy` for numerical and statistical routines
- `statsmodels` for time-series diagnostics
- `yfinance` for market data access
- `arch` for volatility-modelling workflows

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the scripts from the repository root:

```bash
python src/part_a_market_liquidity_analysis.py
python src/part_b_option_pricing_iv_analysis.py
python src/part_c_greeks_portfolio_hedging.py
python src/part_d_var_stress_analysis.py
```

Generated files are written to `results/generated/`, which is ignored by Git. The curated outputs committed to the repository are stored under `results/figures/`, `results/tables/`, and `results/notes/`.

Some parts use live market-data access through `yfinance`; exact numerical results may change if the data provider updates historical data or if the scripts are run at a later date.

## Example results

The repository includes representative figures and tables from the analysis.

![Price and Returns](results/figures/01_price_and_returns.png)

![Rolling Volatility](results/figures/02_rolling_volatility.png)

![Implied Volatility Smile](results/figures/06_implied_volatility_smile.png)

## Report

The final project report is stored under `report/Financial_Risk_Analysis_Report.pdf`.

## Future improvements

- Incorporate alternative option-pricing models, such as stochastic-volatility or jump-diffusion models.
- Extend VaR estimation using Monte Carlo simulation and compare it with historical and parametric VaR.
- Add VaR backtesting to evaluate forecast reliability across different market regimes.
- Compare hedging strategies under changing liquidity and volatility assumptions.

## Author

Bibek Nagpal  
BITS Pilani
