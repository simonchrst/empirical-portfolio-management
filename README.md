# Empirical Portfolio Management

Python research project covering empirical asset pricing, international equity momentum, portfolio construction, retirement allocation and long-horizon investment policy. Developed as part of the Portfolio Management course, Master of Finance, Frankfurt School of Finance & Management (2026).

## Research overview

| Module | Methodology | Universe |
|---|---|---|
| Hedge funds | CAPM, four-factor OLS, conditional beta, AR(1) | 8 hedge fund indices |
| International momentum | Monthly long-only 12–1 momentum, factor attribution, Newey–West HAC inference | 20 developed equity markets |
| Portfolio replication | Long-only tangency, minimum variance, inverse volatility, maximum diversification, equal risk contribution and benchmark allocations | 30 DJIA stocks, 10 portfolios |
| Retirement management | Monthly rebalanced strategic ETF allocations versus a 60/40 benchmark | 16 ETFs, 7 portfolios |
| Windfall investment | Historical rolling 30-year buy-and-hold cohorts, drifting weights and perfect-hindsight timing | 11 policy allocations, 832 start dates |

## Selected empirical results

| Analysis | Reported finding |
|---|---|
| Hedge fund aggregate | CAPM beta 0.302; monthly alpha 0.151%; R² 0.663 (Jan 2005–Apr 2026) |
| International momentum | 12.24% annualized arithmetic return; 11.22% CAGR; 17.56% volatility; Sharpe 0.557; maximum drawdown −60.57% (Jan 1992–Dec 2025) |
| Momentum factor attribution | Monthly four-factor alpha 0.082%, HAC p-value 0.621; no statistically established abnormal return |
| DJIA portfolio comparison | Ex-post tangency Sharpe 1.392; mean-variance utility 0.1443 |
| Retirement allocation | SPY plus alternatives: 10.75% annualized arithmetic return, Sharpe 0.755; equal-weight 16-ETF allocation: 11.34% volatility (115 common months) |
| Windfall policy | Initial 60/40 allocation: average terminal wealth €1.63 million from €100,000 over 30 years; average annualized volatility 11.73% |
| Market timing | 59 perfectly selected historical equity months were sufficient to exceed passive equity terminal wealth in the hindsight experiment |

These are historical results reported in the academic analysis, not forecasts or evidence of guaranteed outperformance.

## Repository structure

```text
empirical-portfolio-management/
├── README.md
├── requirements.txt
├── .gitignore
├── Data/
│   ├── HW_Factors.csv
│   ├── HW_Hedge Fund.csv
│   ├── HW_World.csv
│   ├── HW_Prices.csv
│   └── HW_ETFs.csv
├── src/
│   ├── capm_analysis.py
│   ├── part2_international_momentum.py
│   ├── part3_portfolio_replication.py
│   ├── part3_portfolio_performance.py
│   ├── part4_retirement_management.py
│   └── part5_windfall_investment.py
└── reports/
    └── research_report.pdf
```

The data files are required locally; they may be omitted from the public repository where redistribution is not authorized. The report is intended to be available in PDF format.

## Installation and execution

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
python src/capm_analysis.py
python src/part2_international_momentum.py
python src/part3_portfolio_replication.py
python src/part3_portfolio_performance.py
python src/part4_retirement_management.py
python src/part5_windfall_investment.py
```

Run portfolio replication before portfolio performance: the former generates `src/part3_inception_weights.csv`, which the latter reads. Scripts save their CSV tables and PNG charts in `src/`. No API key is required by these scripts. Dependency versions are not pinned; the commands have not been independently execution-tested for this repository layout.

## Methodological limitations

- Hedge fund factor intercepts do not establish manager skill; serial correlation and omitted risks may affect interpretation.
- Momentum excludes the most recent month and assumes costless monthly rebalancing. HAC inference uses 12 lags.
- DJIA full-sample portfolio rankings are retrospective: optimized weights use returns through June 2014, and December 2024 share counts proxy for unavailable January 2024 counts. These results are not an investable January 2004 backtest.
- ETF comparisons use the common available history and assume costless monthly rebalancing.
- Windfall portfolios are not rebalanced; historical 30-year cohorts overlap. Perfect-hindsight timing is a diagnostic, not a feasible trading strategy.

## Data and acknowledgments

The five input datasets were supplied for the Portfolio Management course, including Fama–French-style factor data and HFRI hedge fund index returns. Obtain the original course datasets through authorized channels and respect applicable redistribution restrictions. No license to redistribute third-party data is implied.

Academic project — Simon Christ, Frankfurt School of Finance & Management. Academic research only; not individualized investment advice.
