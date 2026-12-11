from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR.parent / "Data" / "HW_ETFs.csv"
ANNUAL_RISK_FREE_RATE = 0.01
ANNUALIZATION = 12


def portfolio_weights() -> dict[str, pd.Series]:
    """Build the seven requested target allocations by ETF ticker."""
    tickers = [
        "SPY",
        "IWM",
        "FEZ",
        "EEM",
        "TLT",
        "AGG",
        "JNK",
        "LQD",
        "MTUM",
        "SIZE",
        "VLUE",
        "USMV",
        "USRT",
        "QAI",
        "IGF",
        "PSP",
    ]
    portfolios: dict[str, pd.Series] = {}

    def make_weights(allocation: dict[str, float]) -> pd.Series:
        weights = pd.Series(0.0, index=tickers)
        weights.loc[list(allocation)] = list(allocation.values())
        if not np.isclose(weights.sum(), 1.0):
            raise ValueError("Portfolio weights must sum to 100%.")
        return weights

    portfolios["i. Baseline 60/40 (SPY/TLT)"] = make_weights(
        {"SPY": 0.60, "TLT": 0.40}
    )
    portfolios["ii. Global equity + TLT"] = make_weights(
        {"IWM": 0.30, "FEZ": 0.15, "EEM": 0.15, "TLT": 0.40}
    )
    portfolios["iii. SPY + diversified bonds"] = make_weights(
        {"SPY": 0.60, "AGG": 0.40 / 3, "JNK": 0.40 / 3, "LQD": 0.40 / 3}
    )
    portfolios["iv. Equal-weight equity and fixed income"] = make_weights(
        {
            **{ticker: 0.60 / 4 for ticker in ["SPY", "IWM", "FEZ", "EEM"]},
            **{ticker: 0.40 / 4 for ticker in ["TLT", "AGG", "JNK", "LQD"]},
        }
    )
    portfolios["v. Equity factors + TLT"] = make_weights(
        {
            **{ticker: 0.60 / 4 for ticker in ["MTUM", "SIZE", "VLUE", "USMV"]},
            "TLT": 0.40,
        }
    )
    portfolios["vi. SPY + alternatives"] = make_weights(
        {
            "SPY": 0.60,
            **{ticker: 0.40 / 4 for ticker in ["USRT", "QAI", "IGF", "PSP"]},
        }
    )
    portfolios["vii. Equal-weight all 16 ETFs"] = make_weights(
        {ticker: 1 / 16 for ticker in tickers}
    )
    return portfolios


def load_price_data() -> pd.DataFrame:
    prices = pd.read_csv(DATA_FILE, encoding="utf-8-sig", index_col=0)
    prices.index = pd.PeriodIndex(
        pd.to_datetime(prices.index.astype(str), format="%Y%m"), freq="M"
    )
    prices.columns = [
        match.group(1) if (match := re.search(r"\(([A-Z]+)\)", column)) else column
        for column in prices.columns
    ]
    prices = prices.apply(pd.to_numeric, errors="raise")
    if prices.index.has_duplicates:
        raise ValueError("ETF prices must have unique monthly dates.")
    if np.isinf(prices.to_numpy(dtype=float)).any():
        raise ValueError("ETF prices contain infinite values.")
    return prices


def main() -> None:
    prices = load_price_data()
    portfolios = portfolio_weights()
    all_tickers = list(portfolios.values())[0].index
    missing_tickers = set(all_tickers) - set(prices.columns)
    if missing_tickers:
        raise ValueError(f"Required ETF price columns are missing: {sorted(missing_tickers)}")

    # Restrict every strategy to the same period with complete price history.
    common_prices = prices.loc[:, all_tickers].dropna()
    if common_prices.empty:
        raise ValueError("The 16 ETFs have no common period with available prices.")
    common_returns = common_prices.pct_change().dropna()
    if common_returns.empty:
        raise ValueError("No common ETF return observations are available.")

    weights_frame = pd.DataFrame(portfolios)
    if not np.allclose(weights_frame.sum(axis=0), 1.0):
        raise ValueError("At least one ETF portfolio is not fully invested.")
    returns = common_returns @ weights_frame
    risk_free_monthly = ANNUAL_RISK_FREE_RATE / ANNUALIZATION

    results = []
    for portfolio_name in returns:
        series = returns[portfolio_name]
        annualized_mean = series.mean() * ANNUALIZATION
        annualized_volatility = series.std(ddof=1) * np.sqrt(ANNUALIZATION)
        sharpe = (
            (annualized_mean - ANNUAL_RISK_FREE_RATE) / annualized_volatility
            if annualized_volatility > 0
            else np.nan
        )
        wealth = (1 + series).cumprod()
        wealth_with_initial = pd.concat(
            [pd.Series([1.0], index=[series.index[0] - 1]), wealth]
        )
        drawdown = wealth_with_initial / wealth_with_initial.cummax() - 1
        results.append(
            {
                "Portfolio": portfolio_name,
                "Observations": len(series),
                "Annualized_return_arithmetic": annualized_mean,
                "Annualized_volatility": annualized_volatility,
                "Maximum_drawdown": drawdown.min(),
                "Sharpe_ratio_RF_1pct": sharpe,
                "CAGR": wealth.iloc[-1] ** (ANNUALIZATION / len(series)) - 1,
                "Ending_wealth_from_1": wealth.iloc[-1],
            }
        )
    summary = pd.DataFrame(results)
    summary.to_csv(
        PROJECT_DIR / "part4_performance_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    weights_frame.to_csv(
        PROJECT_DIR / "part4_portfolio_weights.csv", float_format="%.8f"
    )

    wealth = (1 + returns).cumprod()
    fig, axis = plt.subplots(figsize=(14, 8))
    for portfolio_name in wealth:
        axis.plot(
            wealth.index.to_timestamp(),
            wealth[portfolio_name],
            linewidth=2.2 if portfolio_name.startswith("i.") else 1.55,
            label=portfolio_name,
        )
    axis.set_title(
        "Retirement ETF Portfolios: Growth of $1 "
        f"({returns.index[0]}–{returns.index[-1]})"
    )
    axis.set_ylabel("Portfolio value (monthly rebalanced)")
    axis.set_xlabel("Date")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part4_cumulative_performance.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    baseline = summary.loc[summary["Portfolio"].str.startswith("i.")].iloc[0]
    comparison_rows = []
    for _, row in summary.iterrows():
        comparison_rows.append(
            {
                "Portfolio": row["Portfolio"],
                "Return_difference_vs_baseline": (
                    row["Annualized_return_arithmetic"]
                    - baseline["Annualized_return_arithmetic"]
                ),
                "Volatility_difference_vs_baseline": (
                    row["Annualized_volatility"]
                    - baseline["Annualized_volatility"]
                ),
                "Sharpe_difference_vs_baseline": (
                    row["Sharpe_ratio_RF_1pct"] - baseline["Sharpe_ratio_RF_1pct"]
                ),
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        PROJECT_DIR / "part4_vs_baseline.csv",
        index=False,
        float_format="%.8f",
    )

    print(
        f"Common sample: {len(returns)} monthly returns, "
        f"{returns.index[0]} through {returns.index[-1]}."
    )
    print(
        f"Annual risk-free rate: {ANNUAL_RISK_FREE_RATE:.2%}; "
        f"monthly rate used for Sharpe: {risk_free_monthly:.4%}."
    )
    print(
        summary.to_string(
            index=False,
            formatters={
                "Annualized_return_arithmetic": "{:.2%}".format,
                "Annualized_volatility": "{:.2%}".format,
                "Maximum_drawdown": "{:.2%}".format,
                "Sharpe_ratio_RF_1pct": "{:.3f}".format,
                "CAGR": "{:.2%}".format,
                "Ending_wealth_from_1": "{:.3f}".format,
            },
        )
    )
    best_sharpe = summary.loc[summary["Sharpe_ratio_RF_1pct"].idxmax()]
    best_return = summary.loc[summary["Annualized_return_arithmetic"].idxmax()]
    print(
        f"\nHighest Sharpe: {best_sharpe['Portfolio']} "
        f"({best_sharpe['Sharpe_ratio_RF_1pct']:.3f}); "
        f"highest arithmetic return: {best_return['Portfolio']} "
        f"({best_return['Annualized_return_arithmetic']:.2%})."
    )


if __name__ == "__main__":
    main()
