from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
FACTORS_FILE = PROJECT_DIR.parent / "Data" / "HW_Factors.csv"
INITIAL_WEALTH = 100_000.0
POLICY_YEARS = 30
POLICY_MONTHS = POLICY_YEARS * 12
POLICY_EQUITY_ALLOCATIONS = np.arange(0, 101, 10)
CONSTANT_RISK_FREE_RATE = 0.01
ANNUALIZATION = 12


def load_factor_returns() -> pd.DataFrame:
    """Load factor and risk-free returns and convert percentage points to decimals."""
    factors = pd.read_csv(FACTORS_FILE, encoding="utf-8-sig", index_col=0)
    factors.index = pd.PeriodIndex(
        pd.to_datetime(factors.index.astype(str), format="%Y%m"), freq="M"
    )
    if factors.index.has_duplicates or factors.isna().any().any():
        raise ValueError("Factor data must have unique dates and no missing observations.")
    required = {"Mkt-RF", "RF"}
    if not required.issubset(factors.columns):
        raise ValueError(f"Factor data must include {sorted(required)}.")
    factors = factors.loc[:, ["Mkt-RF", "RF"]].astype(float) / 100
    factors["Equity"] = factors["Mkt-RF"] + factors["RF"]
    factors["Bond"] = factors["RF"]
    return factors


def policy_portfolio_analysis(
    factors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate un-rebalanced stock/bond portfolios over rolling 30-year horizons."""
    start_positions = np.arange(0, len(factors) - POLICY_MONTHS)
    if len(start_positions) != 832:
        raise ValueError(
            f"Expected 832 possible receipt months; found {len(start_positions)}."
        )

    rows = []
    cumulative_rows = []
    equity_monthly_rf = CONSTANT_RISK_FREE_RATE / ANNUALIZATION

    for equity_percent in POLICY_EQUITY_ALLOCATIONS:
        equity_weight = equity_percent / 100
        bond_weight = 1 - equity_weight
        for start_position in start_positions:
            start_date = factors.index[start_position]
            window = factors.iloc[
                start_position + 1 : start_position + POLICY_MONTHS + 1
            ]
            equity_growth = (1 + window["Equity"].to_numpy()).cumprod()
            bond_growth = (1 + window["Bond"].to_numpy()).cumprod()
            portfolio_wealth = INITIAL_WEALTH * (
                equity_weight * equity_growth + bond_weight * bond_growth
            )
            portfolio_returns = np.diff(
                np.concatenate(([INITIAL_WEALTH], portfolio_wealth))
            ) / np.concatenate(([INITIAL_WEALTH], portfolio_wealth[:-1]))

            terminal_balance = float(portfolio_wealth[-1])
            annualized_geometric_return = (
                terminal_balance / INITIAL_WEALTH
            ) ** (1 / POLICY_YEARS) - 1
            annualized_arithmetic_return = float(
                np.mean(portfolio_returns) * ANNUALIZATION
            )
            annualized_volatility = float(
                np.std(portfolio_returns, ddof=1) * np.sqrt(ANNUALIZATION)
            )
            monthly_excess = portfolio_returns - equity_monthly_rf
            monthly_volatility = np.std(portfolio_returns, ddof=1)
            annualized_sharpe = (
                float(np.mean(monthly_excess) / monthly_volatility * np.sqrt(ANNUALIZATION))
                if monthly_volatility > 0
                else np.nan
            )
            rows.append(
                {
                    "Equity_allocation_pct": equity_percent,
                    "Bond_allocation_pct": 100 - equity_percent,
                    "Windfall_month_end": str(start_date),
                    "First_holding_return_month": str(window.index[0]),
                    "Last_holding_return_month": str(window.index[-1]),
                    "Terminal_balance": terminal_balance,
                    "Annualized_geometric_return": annualized_geometric_return,
                    "Annualized_arithmetic_return": annualized_arithmetic_return,
                    "Annualized_volatility": annualized_volatility,
                    "Annualized_sharpe_rf_1pct": annualized_sharpe,
                }
            )
            cumulative_rows.append(
                {
                    "Equity_allocation_pct": equity_percent,
                    "Windfall_month_end": str(start_date),
                    "Terminal_balance": terminal_balance,
                }
            )

    cohort_results = pd.DataFrame(rows)
    averages = (
        cohort_results.groupby("Equity_allocation_pct", sort=True)
        .agg(
            Bond_allocation_pct=("Bond_allocation_pct", "first"),
            Number_of_receipt_dates=("Windfall_month_end", "count"),
            Average_30_year_terminal_balance=("Terminal_balance", "mean"),
            Average_annualized_geometric_return=(
                "Annualized_geometric_return",
                "mean",
            ),
            Average_annualized_arithmetic_return=(
                "Annualized_arithmetic_return",
                "mean",
            ),
            Average_annualized_volatility=("Annualized_volatility", "mean"),
            Average_annualized_sharpe=("Annualized_sharpe_rf_1pct", "mean"),
        )
        .reset_index()
    )
    return cohort_results, averages


def market_timing_analysis(
    factors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    """Compare buy-and-hold equity with perfect-hindsight top-k equity months."""
    equity_returns = factors["Equity"].to_numpy()
    bond_returns = factors["Bond"].to_numpy()
    market_excess_returns = factors["Mkt-RF"].to_numpy()
    if np.any(1 + equity_returns <= 0) or np.any(1 + bond_returns <= 0):
        raise ValueError("Gross monthly market and risk-free returns must be positive.")

    passive_wealth = INITIAL_WEALTH * np.prod(1 + equity_returns)
    monthly_relative_benefit = (1 + equity_returns) / (1 + bond_returns)
    ranking = np.argsort(-market_excess_returns, kind="stable")
    ranked_benefits = monthly_relative_benefit[ranking]

    baseline_bond_wealth = INITIAL_WEALTH * np.prod(1 + bond_returns)
    cumulative_relative_benefit = np.cumprod(ranked_benefits)
    timing_wealth = baseline_bond_wealth * cumulative_relative_benefit

    first_outperforming = np.flatnonzero(timing_wealth > passive_wealth)
    minimum_months = (
        int(first_outperforming[0] + 1) if len(first_outperforming) else None
    )

    timing_rows = [
        {
            "Strategy": "Passive: 100% equity",
            "Equity_months": len(factors),
            "Terminal_balance": passive_wealth,
            "Outperforms_passive": False,
        },
        {
            "Strategy": "All bonds: 100% RF",
            "Equity_months": 0,
            "Terminal_balance": baseline_bond_wealth,
            "Outperforms_passive": baseline_bond_wealth > passive_wealth,
        },
    ]
    for k in range(1, len(factors) + 1):
        timing_rows.append(
            {
                "Strategy": f"Perfect timing: top {k} equity months",
                "Equity_months": k,
                "Terminal_balance": timing_wealth[k - 1],
                "Outperforms_passive": timing_wealth[k - 1] > passive_wealth,
            }
        )
    timing_results = pd.DataFrame(timing_rows)

    path_rows = []
    representative_ks = sorted(
        set(
            k
            for k in [1, 2, 3, 4, 5, 10, 20, 50, minimum_months, len(factors)]
            if k is not None and 1 <= k <= len(factors)
        )
    )
    cumulative_bond = np.cumprod(1 + bond_returns)
    for k in representative_ks:
        invested_months = set(ranking[:k].tolist())
        monthly_returns = np.where(
            np.isin(np.arange(len(factors)), list(invested_months)),
            equity_returns,
            bond_returns,
        )
        wealth_path = INITIAL_WEALTH * np.cumprod(1 + monthly_returns)
        for date, wealth in zip(factors.index, wealth_path, strict=True):
            path_rows.append(
                {
                    "Month": str(date),
                    "Strategy": f"Perfect timing: top {k} months",
                    "Terminal_balance": float(wealth),
                }
            )
    passive_path = INITIAL_WEALTH * np.cumprod(1 + equity_returns)
    bond_path = INITIAL_WEALTH * cumulative_bond
    for date, equity_wealth, bond_wealth in zip(
        factors.index, passive_path, bond_path, strict=True
    ):
        path_rows.extend(
            [
                {
                    "Month": str(date),
                    "Strategy": "Passive: 100% equity",
                    "Terminal_balance": float(equity_wealth),
                },
                {
                    "Month": str(date),
                    "Strategy": "All bonds: 100% RF",
                    "Terminal_balance": float(bond_wealth),
                },
            ]
        )
    return timing_results, pd.DataFrame(path_rows), minimum_months


def main() -> None:
    factors = load_factor_returns()
    policy_cohorts, policy_averages = policy_portfolio_analysis(factors)
    policy_cohorts.to_csv(
        PROJECT_DIR / "part5_policy_cohort_results.csv",
        index=False,
        float_format="%.8f",
    )
    policy_averages.to_csv(
        PROJECT_DIR / "part5_policy_average_metrics.csv",
        index=False,
        float_format="%.8f",
    )

    fig, axis = plt.subplots(figsize=(12, 7))
    for equity_percent, group in policy_cohorts.groupby("Equity_allocation_pct"):
        axis.plot(
            pd.PeriodIndex(group["Windfall_month_end"], freq="M").to_timestamp(),
            group["Terminal_balance"] / 1_000_000,
            linewidth=1.2,
            label=f"{equity_percent}% equity",
        )
    axis.set_title("30-Year Windfall Balance by Receipt Month and Policy Allocation")
    axis.set_ylabel("Balance after 30 years (€ millions)")
    axis.set_xlabel("Windfall received at month-end")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part5_policy_terminal_balances.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    metric_specs = [
        (
            "Average_annualized_geometric_return",
            "Average 30-Year Annualized Geometric Return",
            "Annualized return",
        ),
        (
            "Average_annualized_volatility",
            "Average Annualized Volatility of Drifting-Weight Portfolio",
            "Annualized volatility",
        ),
        (
            "Average_annualized_sharpe",
            "Average Annualized Sharpe Ratio (1% Constant Risk-Free Rate)",
            "Sharpe ratio",
        ),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 13), sharex=True)
    for axis, (column, title, ylabel) in zip(axes, metric_specs, strict=True):
        axis.plot(
            policy_averages["Equity_allocation_pct"],
            policy_averages[column],
            marker="o",
            linewidth=2,
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Initial equity allocation (%)")
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part5_policy_average_metrics.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    cohort_metric_specs = [
        (
            "Annualized_geometric_return",
            "30-Year Annualized Geometric Return by Receipt Date",
            "Annualized geometric return",
        ),
        (
            "Annualized_volatility",
            "Annualized Volatility by Receipt Date",
            "Annualized volatility",
        ),
        (
            "Annualized_sharpe_rf_1pct",
            "Annualized Sharpe Ratio by Receipt Date (1% Constant RF)",
            "Sharpe ratio",
        ),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(13, 15), sharex=True)
    for axis, (column, title, ylabel) in zip(
        axes, cohort_metric_specs, strict=True
    ):
        for equity_percent, group in policy_cohorts.groupby(
            "Equity_allocation_pct", sort=True
        ):
            axis.plot(
                pd.PeriodIndex(group["Windfall_month_end"], freq="M").to_timestamp(),
                group[column],
                linewidth=0.9,
                label=f"{equity_percent}% equity",
            )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Windfall received at month-end")
    axes[0].legend(ncol=2, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part5_policy_metrics_by_receipt_date.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    timing_results, timing_paths, minimum_months = market_timing_analysis(factors)
    timing_results.to_csv(
        PROJECT_DIR / "part5_market_timing_results.csv",
        index=False,
        float_format="%.8f",
    )
    timing_paths.to_csv(
        PROJECT_DIR / "part5_market_timing_paths.csv",
        index=False,
        float_format="%.8f",
    )

    fig, axis = plt.subplots(figsize=(12, 7))
    selected_strategies = [
        "Passive: 100% equity",
        "All bonds: 100% RF",
        "Perfect timing: top 1 months",
        "Perfect timing: top 10 months",
        "Perfect timing: top 50 months",
        "Perfect timing: top 100 months",
    ]
    if minimum_months is not None:
        selected_strategies.append(f"Perfect timing: top {minimum_months} months")
    for strategy, group in timing_paths[
        timing_paths["Strategy"].isin(selected_strategies)
    ].groupby("Strategy", sort=False):
        axis.plot(
            pd.PeriodIndex(group["Month"], freq="M").to_timestamp(),
            group["Terminal_balance"] / 1_000_000,
            linewidth=1.6,
            label=strategy,
        )
    axis.set_title("Perfect-Hindsight Market Timing: Selected Equity Months")
    axis.set_ylabel("Wealth (€ millions)")
    axis.set_xlabel("Month")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part5_market_timing_paths.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    timing_curve = timing_results.loc[
        timing_results["Strategy"].str.startswith("Perfect timing:")
    ]
    fig, axis = plt.subplots(figsize=(11, 7))
    axis.plot(
        timing_curve["Equity_months"],
        timing_curve["Terminal_balance"],
        linewidth=1.8,
        label="Perfect-hindsight timing",
    )
    axis.axhline(
        passive_wealth := timing_results.loc[
            timing_results["Strategy"] == "Passive: 100% equity",
            "Terminal_balance",
        ].iloc[0],
        color="firebrick",
        linestyle="--",
        linewidth=1.8,
        label="Passive 100% equity",
    )
    if minimum_months is not None:
        axis.axvline(
            minimum_months,
            color="darkgreen",
            linestyle=":",
            label=f"First to outperform: {minimum_months} months",
        )
    axis.set_yscale("log")
    axis.set_title("Terminal Wealth vs. Number of Perfectly Predicted Equity Months")
    axis.set_xlabel("Number of months invested in equity (selected with hindsight)")
    axis.set_ylabel("Terminal wealth (€; logarithmic scale)")
    axis.grid(alpha=0.25, which="both")
    axis.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part5_market_timing_terminal_wealth.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        f"Factor sample: {len(factors)} months, {factors.index[0]} to "
        f"{factors.index[-1]}; policy receipt months: "
        f"{len(policy_cohorts['Windfall_month_end'].unique())}."
    )
    print("\nPolicy portfolios, averages across receipt dates:")
    print(
        policy_averages.to_string(
            index=False,
            formatters={
                "Average_30_year_terminal_balance": "€{:,.0f}".format,
                "Average_annualized_geometric_return": "{:.2%}".format,
                "Average_annualized_arithmetic_return": "{:.2%}".format,
                "Average_annualized_volatility": "{:.2%}".format,
                "Average_annualized_sharpe": "{:.3f}".format,
            },
        )
    )
    print("\nMarket timing terminal balances:")
    print(
        timing_results.loc[
            timing_results["Strategy"].isin(
                [
                    "Passive: 100% equity",
                    "All bonds: 100% RF",
                    "Perfect timing: top 1 equity months",
                    "Perfect timing: top 2 equity months",
                    "Perfect timing: top 3 equity months",
                    "Perfect timing: top 4 equity months",
                    "Perfect timing: top 5 equity months",
                    f"Perfect timing: top {minimum_months} equity months",
                ]
            )
            | timing_results["Equity_months"].isin([10, 20, 50, 100, len(factors)])
        ].to_string(
            index=False,
            formatters={"Terminal_balance": "€{:,.0f}".format},
        )
    )
    if minimum_months is None:
        print("\nNo top-k timing strategy outperformed passive equity.")
    else:
        print(
            f"\nMinimum perfectly predicted equity months to outperform passive "
            f"buy-and-hold: {minimum_months}."
        )


if __name__ == "__main__":
    main()
