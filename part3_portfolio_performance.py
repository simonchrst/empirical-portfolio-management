from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR.parent / "Data" / "HW_Prices.csv"
WEIGHTS_FILE = PROJECT_DIR / "part3_inception_weights.csv"
RISK_AVERSION = 5.0
ANNUALIZATION = 12


def load_price_data() -> pd.DataFrame:
    """Load monthly constituent and DJIA prices from the assignment file."""
    prices = pd.read_csv(DATA_FILE, encoding="utf-8-sig", header=4, index_col=0)
    prices.index = pd.PeriodIndex(
        pd.to_datetime(prices.index.astype(str), format="%Y%m"), freq="M"
    )
    prices = prices.apply(pd.to_numeric, errors="raise")
    if prices.index.has_duplicates or prices.isna().any().any():
        raise ValueError("Price data must have unique months and no missing values.")
    if "DJIA" not in prices.columns:
        raise ValueError("DJIA index prices are missing from the input file.")
    return prices


def main() -> None:
    prices = load_price_data()
    weights = pd.read_csv(WEIGHTS_FILE, index_col="Ticker")
    tickers = prices.columns.drop("DJIA")
    missing_tickers = set(tickers) - set(weights.index)
    if missing_tickers:
        raise ValueError(f"Portfolio weights are missing tickers: {sorted(missing_tickers)}")
    weights = weights.loc[tickers]
    if not np.allclose(weights.sum(axis=0), 1.0, atol=1e-7):
        raise ValueError("Every portfolio must have fully invested weights.")

    stock_returns = prices.loc[:, tickers].pct_change().dropna()
    djia_returns = prices["DJIA"].pct_change().dropna()
    portfolio_returns = stock_returns @ weights
    portfolio_returns["DJIA Index"] = djia_returns.loc[portfolio_returns.index]

    if portfolio_returns.index[0] != pd.Period("2004-02", freq="M"):
        raise ValueError("Expected first computable holding-period return in February 2004.")
    if portfolio_returns.index[-1] != pd.Period("2024-12", freq="M"):
        raise ValueError("Expected the full available sample through December 2024.")
    if len(portfolio_returns) != 251:
        raise ValueError(f"Expected 251 monthly returns; found {len(portfolio_returns)}.")

    performance = []
    for portfolio_name in portfolio_returns.columns:
        returns = portfolio_returns[portfolio_name]
        annualized_mean = returns.mean() * ANNUALIZATION
        annualized_variance = returns.var(ddof=1) * ANNUALIZATION
        annualized_volatility = np.sqrt(annualized_variance)
        sharpe = (
            annualized_mean / annualized_volatility
            if annualized_volatility > 0
            else np.nan
        )
        utility = annualized_mean - (
            RISK_AVERSION / 2
        ) * annualized_variance
        performance.append(
            {
                "Portfolio": portfolio_name,
                "Observations": len(returns),
                "Mean_monthly_return": returns.mean(),
                "Mean_annualized_arithmetic_return": annualized_mean,
                "Annualized_volatility": annualized_volatility,
                "Skewness": returns.skew(),
                "Minimum_monthly_return": returns.min(),
                "Sharpe_ratio_annualized": sharpe,
                "Mean_variance_utility_annualized": utility,
                "Ending_wealth_from_1": (1 + returns).prod(),
                "Maximum_drawdown": (
                    (1 + returns).cumprod()
                    / (1 + returns).cumprod().cummax()
                    - 1
                ).min(),
            }
        )

    summary = pd.DataFrame(performance).sort_values(
        "Mean_variance_utility_annualized", ascending=False
    )
    summary.to_csv(
        PROJECT_DIR / "part3_performance_metrics.csv",
        index=False,
        float_format="%.8f",
    )

    cumulative_wealth = (1 + portfolio_returns).cumprod()
    fig, axis = plt.subplots(figsize=(14, 8))
    for column in cumulative_wealth:
        linewidth = 2.7 if column == "DJIA Index" else 1.45
        alpha = 1.0 if column == "DJIA Index" else 0.84
        axis.plot(
            cumulative_wealth.index.to_timestamp(),
            cumulative_wealth[column],
            label=column,
            linewidth=linewidth,
            alpha=alpha,
        )
    axis.set_title("Portfolio Replication: Growth of $1, February 2004–December 2024")
    axis.set_ylabel("Cumulative wealth (monthly rebalanced)")
    axis.set_xlabel("Date")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part3_portfolio_performance.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        f"Performance sample: {len(portfolio_returns)} monthly returns, "
        f"{portfolio_returns.index[0]} to {portfolio_returns.index[-1]}."
    )
    print(
        "Risk-free rate: 0. Mean-variance utility uses annualized arithmetic "
        f"mean minus {RISK_AVERSION}/2 times annualized variance."
    )
    print(summary.to_string(
        index=False,
        formatters={
            "Mean_monthly_return": "{:.3%}".format,
            "Mean_annualized_arithmetic_return": "{:.2%}".format,
            "Annualized_volatility": "{:.2%}".format,
            "Skewness": "{:.3f}".format,
            "Minimum_monthly_return": "{:.2%}".format,
            "Sharpe_ratio_annualized": "{:.3f}".format,
            "Mean_variance_utility_annualized": "{:.4f}".format,
            "Ending_wealth_from_1": "{:.3f}".format,
            "Maximum_drawdown": "{:.2%}".format,
        },
    ))
    best = summary.iloc[0]
    print(
        f"\nHighest full-sample mean-variance utility: {best['Portfolio']} "
        f"(utility={best['Mean_variance_utility_annualized']:.4f})."
    )
    print(
        "This is an ex-post ranking: any portfolio whose weights use future "
        "share counts or returns was not knowable on January 1, 2004."
    )


if __name__ == "__main__":
    main()
