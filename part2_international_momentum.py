from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR.parent / "Data"
WORLD_FILE = DATA_DIR / "HW_World.csv"
FACTORS_FILE = DATA_DIR / "HW_Factors.csv"
FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "Mom"]
ANNUALIZATION = 12


def load_monthly_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load country and factor returns as decimals indexed by calendar month."""
    world = pd.read_csv(WORLD_FILE, encoding="utf-8-sig", index_col=0)
    factors = pd.read_csv(FACTORS_FILE, encoding="utf-8-sig", index_col=0)

    world.index = pd.PeriodIndex(
        pd.to_datetime(world.index.astype(str), format="%Y%m"), freq="M"
    )
    factors.index = pd.PeriodIndex(
        pd.to_datetime(factors.index.astype(str), format="%Y%m"), freq="M"
    )

    if world.index.has_duplicates or factors.index.has_duplicates:
        raise ValueError("Input data must not contain duplicate monthly dates.")
    if world.shape[1] != 20:
        raise ValueError(f"Expected returns for 20 countries; found {world.shape[1]}.")
    if world.isna().any().any():
        raise ValueError("Country return data contain missing observations.")
    missing_factors = set(FACTOR_COLUMNS + ["RF"]) - set(factors.columns)
    if missing_factors:
        raise ValueError(f"Missing required factor columns: {sorted(missing_factors)}")

    common_months = world.index.intersection(factors.index).sort_values()
    if len(common_months) != len(world.index):
        raise ValueError("Some country return dates do not have matching factor data.")

    return world.loc[common_months] / 100, factors.loc[
        common_months, FACTOR_COLUMNS + ["RF"]
    ] / 100


def form_strategy(
    country_returns: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """Form the specified long-only momentum portfolio with a 12-1 signal."""
    if len(country_returns) <= 12:
        raise ValueError("At least 13 monthly observations are required.")

    portfolio_returns = []
    portfolio_records = []
    for position in range(12, len(country_returns)):
        signal_window = country_returns.iloc[position - 12 : position - 1]
        formation_returns = (1 + signal_window).prod(axis=0) - 1
        ranked_countries = formation_returns.sort_values(kind="stable")
        worst = ranked_countries.index[:3].tolist()
        best = ranked_countries.index[-3:].tolist()
        middle = [
            country
            for country in country_returns.columns
            if country not in best and country not in worst
        ]

        weights = pd.Series(0.0, index=country_returns.columns)
        weights.loc[best] = 4 / 15
        weights.loc[middle] = 1 / 70
        if not np.isclose(weights.sum(), 1) or set(best) & set(worst):
            raise RuntimeError("Momentum portfolio weights or country ranks are invalid.")

        holding_returns = country_returns.iloc[position]
        portfolio_return = float(weights @ holding_returns)
        portfolio_returns.append(portfolio_return)
        portfolio_records.append(
            {
                "Date": country_returns.index[position],
                "Strategy_Return": portfolio_return,
                "Top_3": "; ".join(best),
                "Bottom_3": "; ".join(worst),
                "Weight_Sum": weights.sum(),
            }
        )

    dates = country_returns.index[12:]
    return (
        pd.Series(portfolio_returns, index=dates, name="Momentum"),
        pd.DataFrame(portfolio_records).set_index("Date"),
    )


def annualized_performance(
    returns: pd.Series, risk_free: pd.Series | None = None
) -> dict[str, float]:
    """Calculate annualized arithmetic return, volatility, drawdown, and Sharpe."""
    returns = returns.dropna()
    excess_returns = returns if risk_free is None else returns - risk_free.loc[returns.index]
    wealth = (1 + returns).cumprod()
    wealth_with_initial = pd.concat(
        [pd.Series([1.0], index=[returns.index[0] - 1]), wealth]
    )
    drawdown = wealth_with_initial / wealth_with_initial.cummax() - 1
    monthly_volatility = returns.std(ddof=1)
    sharpe = (
        excess_returns.mean() / monthly_volatility * np.sqrt(ANNUALIZATION)
        if monthly_volatility > 0
        else np.nan
    )

    return {
        "Months": len(returns),
        "Start": str(returns.index[0]),
        "End": str(returns.index[-1]),
        "Average_annualized_return": returns.mean() * ANNUALIZATION,
        "CAGR": wealth.iloc[-1] ** (ANNUALIZATION / len(returns)) - 1,
        "Annualized_volatility": monthly_volatility * np.sqrt(ANNUALIZATION),
        "Maximum_drawdown": drawdown.min(),
        "Sharpe_ratio": sharpe,
        "Ending_wealth": wealth.iloc[-1],
    }


def main() -> None:
    world, factors = load_monthly_data()
    strategy_returns, holdings = form_strategy(world)
    matched_factors = factors.loc[strategy_returns.index]
    strategy_excess = strategy_returns - matched_factors["RF"]

    strategy_metrics = annualized_performance(
        strategy_returns, matched_factors["RF"]
    )
    strategy_metrics["Portfolio"] = "International Momentum"

    factor_metrics = []
    for factor_name in FACTOR_COLUMNS:
        factor_metrics.append(
            {
                "Portfolio": factor_name,
                **annualized_performance(matched_factors[factor_name]),
            }
        )
    performance = pd.DataFrame([strategy_metrics, *factor_metrics])
    performance.to_csv(
        PROJECT_DIR / "international_momentum_performance.csv",
        index=False,
        float_format="%.6f",
    )

    factor_model = sm.OLS(
        strategy_excess,
        sm.add_constant(matched_factors[FACTOR_COLUMNS]),
    ).fit()
    hac_model = factor_model.get_robustcov_results(cov_type="HAC", maxlags=12)
    regression_rows = []
    for position, parameter in enumerate(factor_model.params.index):
        regression_rows.append(
            {
                "Term": "Alpha" if parameter == "const" else parameter,
                "Coefficient": factor_model.params.iloc[position],
                "OLS_t_stat": factor_model.tvalues.iloc[position],
                "OLS_p_value": factor_model.pvalues.iloc[position],
                "HAC_t_stat_12_lags": hac_model.tvalues[position],
                "HAC_p_value_12_lags": hac_model.pvalues[position],
                "R_squared": factor_model.rsquared,
                "Adjusted_R_squared": factor_model.rsquared_adj,
                "Observations": int(factor_model.nobs),
            }
        )
    pd.DataFrame(regression_rows).to_csv(
        PROJECT_DIR / "international_momentum_four_factor.csv",
        index=False,
        float_format="%.6f",
    )

    holdings.to_csv(
        PROJECT_DIR / "international_momentum_holdings.csv",
        float_format="%.8f",
    )

    growth = (1 + strategy_returns).cumprod()
    factor_growth = (1 + matched_factors[FACTOR_COLUMNS]).cumprod()
    fig, axis = plt.subplots(figsize=(12, 7))
    axis.plot(growth.index.to_timestamp(), growth, linewidth=2.2, label="Momentum strategy")
    for factor_name in FACTOR_COLUMNS:
        axis.plot(
            factor_growth.index.to_timestamp(),
            factor_growth[factor_name],
            linewidth=1.2,
            alpha=0.8,
            label=f"{factor_name} factor",
        )
    axis.set_title("International Momentum and Factor Cumulative Returns")
    axis.set_ylabel("Growth of $1 (compounded monthly)")
    axis.set_xlabel("Date")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "international_momentum_cumulative.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        f"Country data: {len(world.columns)} indices, {world.index[0]} to "
        f"{world.index[-1]}; strategy: {len(strategy_returns)} months, "
        f"{strategy_returns.index[0]} to {strategy_returns.index[-1]}."
    )
    print("\nAnnualized performance:")
    print(
        performance.to_string(
            index=False,
            formatters={
                "Average_annualized_return": "{:.2%}".format,
                "CAGR": "{:.2%}".format,
                "Annualized_volatility": "{:.2%}".format,
                "Maximum_drawdown": "{:.2%}".format,
                "Sharpe_ratio": "{:.3f}".format,
                "Ending_wealth": "{:.3f}".format,
            },
        )
    )
    print("\nFour-factor regression on strategy excess returns:")
    print(f"R-squared: {factor_model.rsquared:.4f}")
    print(
        f"Alpha/month: {factor_model.params['const']:.4%}; "
        f"OLS t={factor_model.tvalues['const']:.3f}, "
        f"p={factor_model.pvalues['const']:.4f}; "
        f"12-lag HAC t={hac_model.tvalues[0]:.3f}, "
        f"p={hac_model.pvalues[0]:.4f}"
    )
    print("Factor loadings (HAC t-statistics, 12 lags, with OLS p-values):")
    for position, factor_name in enumerate(FACTOR_COLUMNS, start=1):
        print(
            f"  {factor_name}: {factor_model.params[factor_name]:.4f} "
            f"(HAC t={hac_model.tvalues[position]:.3f}, "
            f"HAC p={hac_model.pvalues[position]:.4f})"
        )


if __name__ == "__main__":
    main()
