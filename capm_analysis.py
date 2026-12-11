from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR.parent / "Data"
HEDGE_FILE = DATA_DIR / "HW_Hedge Fund.csv"
FACTORS_FILE = DATA_DIR / "HW_Factors.csv"


def load_monthly_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load and align the monthly hedge-fund returns and market factors."""
    hedge_file = pd.read_csv(HEDGE_FILE, encoding="utf-8-sig", header=1, index_col=0)
    short_names = list(
        pd.read_csv(HEDGE_FILE, encoding="utf-8-sig", nrows=0).columns[1:]
    )
    hedge_file.index = pd.PeriodIndex(
        pd.to_datetime(hedge_file.index, format="%b-%y"), freq="M"
    )
    hedge_file = hedge_file.apply(
        lambda column: pd.to_numeric(column.astype(str).str.rstrip("%"))
    )

    factors = pd.read_csv(FACTORS_FILE, encoding="utf-8-sig", index_col=0)
    factors.index = pd.PeriodIndex(
        pd.to_datetime(factors.index.astype(str), format="%Y%m"), freq="M"
    )

    common_months = hedge_file.index.intersection(factors.index).sort_values()
    hedge_returns = hedge_file.loc[common_months]
    market_factors = factors.loc[common_months, ["Mkt-RF", "SMB", "HML", "Mom", "RF"]]
    return hedge_returns, market_factors, short_names


def main() -> None:
    hedge_returns, factors, short_names = load_monthly_data()
    market_excess = factors["Mkt-RF"]
    results = []
    fitted_models = {}

    for name, short_name in zip(hedge_returns.columns, short_names, strict=True):
        excess_return = hedge_returns[name] - factors["RF"]
        model = sm.OLS(excess_return, sm.add_constant(market_excess)).fit()
        fitted_models[name] = (short_name, excess_return, model)
        alpha = model.params["const"]
        results.append(
            {
                "Index": short_name,
                "Observations": int(model.nobs),
                "Alpha_monthly_pct": alpha,
                "Alpha_annualized_pct": 12 * alpha,
                "t_alpha": model.tvalues["const"],
                "Beta": model.params["Mkt-RF"],
                "t_beta": model.tvalues["Mkt-RF"],
                "R_squared": model.rsquared,
            }
        )

    summary = pd.DataFrame(results)
    summary.to_csv(PROJECT_DIR / "capm_results.csv", index=False, float_format="%.6f")

    fig, axes = plt.subplots(4, 2, figsize=(13, 17), sharex=True)
    for axis, (name, (short_name, excess_return, model)) in zip(
        axes.flat, fitted_models.items(), strict=True
    ):
        axis.scatter(market_excess, excess_return, s=18, alpha=0.55)
        x_line = pd.Series(
            [market_excess.min(), market_excess.max()], name="Mkt-RF"
        )
        axis.plot(x_line, model.predict(sm.add_constant(x_line)), color="firebrick")
        axis.axhline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.axvline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.set_title(
            f"{short_name}: beta={model.params['Mkt-RF']:.3f}, "
            f"$R^2$={model.rsquared:.3f}"
        )
        axis.set_ylabel("Index excess return (%)")
        axis.grid(alpha=0.2)

    for axis in axes[-1, :]:
        axis.set_xlabel("Market excess return (Mkt-RF, %)")
    fig.suptitle(
        "Hedge Fund Index Monthly Excess Returns vs. Market Excess Returns",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(PROJECT_DIR / "capm_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    four_factor_names = ["Mkt-RF", "SMB", "HML", "Mom"]
    four_factor_returns = factors[four_factor_names]
    four_factor_results = []
    four_factor_models = {}

    for name, short_name in zip(hedge_returns.columns, short_names, strict=True):
        excess_return = hedge_returns[name] - factors["RF"]
        four_factor_model = sm.OLS(
            excess_return, sm.add_constant(four_factor_returns)
        ).fit()
        capm_model = fitted_models[name][2]
        f_statistic, f_pvalue, _ = four_factor_model.compare_f_test(capm_model)
        four_factor_models[name] = (short_name, excess_return, four_factor_model)
        row = {
            "Index": short_name,
            "Observations": int(four_factor_model.nobs),
            "Alpha_monthly_pct": four_factor_model.params["const"],
            "Alpha_annualized_pct": 12 * four_factor_model.params["const"],
            "t_alpha": four_factor_model.tvalues["const"],
        }
        for factor in four_factor_names:
            row[f"{factor}_loading"] = four_factor_model.params[factor]
            row[f"t_{factor}"] = four_factor_model.tvalues[factor]
        row.update(
            {
                "R_squared": four_factor_model.rsquared,
                "Adjusted_R_squared": four_factor_model.rsquared_adj,
                "CAPM_R_squared": capm_model.rsquared,
                "R_squared_improvement": (
                    four_factor_model.rsquared - capm_model.rsquared
                ),
                "F_test_vs_CAPM": f_statistic,
                "F_test_pvalue": f_pvalue,
            }
        )
        four_factor_results.append(row)

    four_factor_summary = pd.DataFrame(four_factor_results)
    four_factor_summary.to_csv(
        PROJECT_DIR / "four_factor_results.csv", index=False, float_format="%.6f"
    )

    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    for axis, (name, (short_name, excess_return, model)) in zip(
        axes.flat, four_factor_models.items(), strict=True
    ):
        fitted_return = model.fittedvalues
        axis.scatter(fitted_return, excess_return, s=18, alpha=0.55)
        bounds = [
            min(fitted_return.min(), excess_return.min()),
            max(fitted_return.max(), excess_return.max()),
        ]
        axis.plot(bounds, bounds, color="firebrick", linewidth=1.5)
        axis.axhline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.axvline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.set_title(f"{short_name}: $R^2$={model.rsquared:.3f}")
        axis.set_xlabel("Fitted excess return (%)")
        axis.set_ylabel("Actual excess return (%)")
        axis.grid(alpha=0.2)

    fig.suptitle(
        "Four-Factor Model: Actual vs. Fitted Hedge Fund Index Returns",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(
        PROJECT_DIR / "four_factor_scatter.png", dpi=180, bbox_inches="tight"
    )
    plt.close(fig)

    down_market = market_excess < 0
    up_market = ~down_market
    conditional_results = []
    conditional_models = {}

    for name, short_name in zip(hedge_returns.columns, short_names, strict=True):
        excess_return = hedge_returns[name] - factors["RF"]
        up_model = sm.OLS(
            excess_return.loc[up_market],
            sm.add_constant(market_excess.loc[up_market]),
        ).fit()
        down_model = sm.OLS(
            excess_return.loc[down_market],
            sm.add_constant(market_excess.loc[down_market]),
        ).fit()

        down_indicator = down_market.astype(int)
        interaction_data = pd.DataFrame(
            {
                "Mkt-RF": market_excess,
                "Down": down_indicator,
                "Mkt-RF:Down": market_excess * down_indicator,
            }
        )
        interaction_model = sm.OLS(
            excess_return, sm.add_constant(interaction_data)
        ).fit()
        beta_up = up_model.params["Mkt-RF"]
        beta_down = down_model.params["Mkt-RF"]
        conditional_models[name] = (
            short_name,
            excess_return,
            up_model,
            down_model,
        )
        conditional_results.append(
            {
                "Index": short_name,
                "Up_observations": int(up_model.nobs),
                "Down_observations": int(down_model.nobs),
                "Up_beta": beta_up,
                "Up_beta_t": up_model.tvalues["Mkt-RF"],
                "Down_beta": beta_down,
                "Down_beta_t": down_model.tvalues["Mkt-RF"],
                "Down_minus_up_beta": beta_down - beta_up,
                "Beta_difference_t": interaction_model.tvalues["Mkt-RF:Down"],
                "Beta_difference_pvalue": interaction_model.pvalues["Mkt-RF:Down"],
            }
        )

    conditional_summary = pd.DataFrame(conditional_results)
    conditional_summary.to_csv(
        PROJECT_DIR / "conditional_beta_results.csv",
        index=False,
        float_format="%.6f",
    )

    fig, axes = plt.subplots(4, 2, figsize=(13, 17), sharex=True)
    for axis, (name, (short_name, excess_return, up_model, down_model)) in zip(
        axes.flat, conditional_models.items(), strict=True
    ):
        axis.scatter(
            market_excess.loc[up_market],
            excess_return.loc[up_market],
            s=18,
            alpha=0.55,
            color="steelblue",
            label="Up market",
        )
        axis.scatter(
            market_excess.loc[down_market],
            excess_return.loc[down_market],
            s=18,
            alpha=0.55,
            color="darkorange",
            label="Down market",
        )
        up_x = pd.Series(
            [0, market_excess.loc[up_market].max()], name="Mkt-RF"
        )
        down_x = pd.Series(
            [market_excess.loc[down_market].min(), 0], name="Mkt-RF"
        )
        axis.plot(
            up_x,
            up_model.predict(sm.add_constant(up_x)),
            color="navy",
            linewidth=1.5,
        )
        axis.plot(
            down_x,
            down_model.predict(sm.add_constant(down_x)),
            color="darkred",
            linewidth=1.5,
        )
        axis.axhline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.axvline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.set_title(
            f"{short_name}: up beta={up_model.params['Mkt-RF']:.3f}, "
            f"down beta={down_model.params['Mkt-RF']:.3f}"
        )
        axis.set_ylabel("Index excess return (%)")
        axis.grid(alpha=0.2)
    for axis in axes[-1, :]:
        axis.set_xlabel("Market excess return (Mkt-RF, %)")
    axes[0, 0].legend()
    fig.suptitle(
        "Hedge Fund Index CAPM Betas in Up and Down Markets", fontsize=15
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(
        PROJECT_DIR / "conditional_beta_scatter.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    ar1_results = []
    for name, short_name in zip(hedge_returns.columns, short_names, strict=True):
        returns = hedge_returns[name]
        ar1_data = pd.concat(
            [returns.rename("Return"), returns.shift(1).rename("Lagged_Return")],
            axis=1,
        ).dropna()
        ar1_model = sm.OLS(
            ar1_data["Return"], sm.add_constant(ar1_data["Lagged_Return"])
        ).fit()
        ar1_results.append(
            {
                "Index": short_name,
                "Observations": int(ar1_model.nobs),
                "AR1_coefficient": ar1_model.params["Lagged_Return"],
                "AR1_t": ar1_model.tvalues["Lagged_Return"],
                "AR1_pvalue": ar1_model.pvalues["Lagged_Return"],
                "R_squared": ar1_model.rsquared,
            }
        )

    ar1_summary = pd.DataFrame(ar1_results)
    ar1_summary.to_csv(
        PROJECT_DIR / "autocorrelation_results.csv",
        index=False,
        float_format="%.6f",
    )

    print(f"Matched sample: {len(factors)} months, {factors.index[0]} to {factors.index[-1]}")
    print(
        summary.to_string(
            index=False,
            formatters={
                "Alpha_monthly_pct": "{:.4f}".format,
                "Alpha_annualized_pct": "{:.4f}".format,
                "t_alpha": "{:.3f}".format,
                "Beta": "{:.4f}".format,
                "t_beta": "{:.3f}".format,
                "R_squared": "{:.4f}".format,
            },
        )
    )
    print("\nAR(1) regressions of monthly index returns:")
    print(
        ar1_summary.to_string(
            index=False,
            formatters={
                "AR1_coefficient": "{:.4f}".format,
                "AR1_t": "{:.3f}".format,
                "AR1_pvalue": "{:.6f}".format,
                "R_squared": "{:.4f}".format,
            },
        )
    )
    print("\nFour-factor regression results:")
    print(
        four_factor_summary.to_string(
            index=False,
            formatters={
                column: "{:.4f}".format
                for column in four_factor_summary.columns
                if column != "Index" and column != "Observations"
            }
            | {"t_alpha": "{:.3f}".format},
        )
    )
    print("\nConditional CAPM betas (up market: Mkt-RF >= 0; down market: Mkt-RF < 0):")
    print(
        conditional_summary.to_string(
            index=False,
            formatters={
                "Up_beta": "{:.4f}".format,
                "Up_beta_t": "{:.3f}".format,
                "Down_beta": "{:.4f}".format,
                "Down_beta_t": "{:.3f}".format,
                "Down_minus_up_beta": "{:.4f}".format,
                "Beta_difference_t": "{:.3f}".format,
                "Beta_difference_pvalue": "{:.4f}".format,
            },
        )
    )


if __name__ == "__main__":
    main()
