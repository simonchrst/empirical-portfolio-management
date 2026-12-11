from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR.parent / "Data" / "HW_Prices.csv"
ESTIMATION_END = "201406"
SHARE_SNAPSHOT_LABEL = "Shares Dec 2024"
OPTIMIZER_TOLERANCE = 1e-12


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Read metadata, monthly prices, and the available share-count snapshot."""
    metadata = pd.read_csv(DATA_FILE, encoding="utf-8-sig", header=None, nrows=4)
    prices = pd.read_csv(DATA_FILE, encoding="utf-8-sig", header=4, index_col=0)
    prices.index = prices.index.astype(str)
    tickers = prices.columns[:-1].tolist()
    prices = prices.loc[:, tickers].apply(pd.to_numeric, errors="raise")
    companies = pd.Series(metadata.iloc[0, 1:31].to_list(), index=tickers)
    groups = pd.Series(metadata.iloc[1, 1:31].to_list(), index=tickers)
    shares = pd.Series(
        pd.to_numeric(metadata.iloc[3, 1:31], errors="raise").to_numpy(),
        index=tickers,
    )

    if len(tickers) != 30:
        raise ValueError(f"Expected 30 Dow constituents; found {len(tickers)}.")
    if prices.isna().any().any():
        raise ValueError("Stock price data contain missing or nonnumeric observations.")
    if not prices.index.is_unique:
        raise ValueError("Price data contain duplicate monthly dates.")
    if groups.isna().any() or len(groups.unique()) != 5:
        raise ValueError("Expected five nonmissing major groups in the metadata.")
    if SHARE_SNAPSHOT_LABEL not in metadata.iloc[:, 0].to_list():
        raise ValueError(f"Could not find share-count row {SHARE_SNAPSHOT_LABEL!r}.")
    for date in ["201406", "202401"]:
        if date not in prices.index:
            raise ValueError(f"Required inception price {date} is absent from the data.")
    return prices, pd.DataFrame({"Company": companies, "Major_Group": groups}), shares


def _simplex_result(
    result: object, portfolio_name: str, allow_zeros: bool = True
) -> np.ndarray:
    """Validate an optimizer result and clean harmless numerical residue."""
    if not result.success:
        raise RuntimeError(
            f"{portfolio_name} optimization failed: {result.message}"
        )
    weights = np.asarray(result.x, dtype=float)
    if allow_zeros:
        weights[np.abs(weights) < 1e-10] = 0.0
    if np.any(weights < -1e-8) or not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise RuntimeError(f"{portfolio_name} returned invalid portfolio weights.")
    weights = np.maximum(weights, 0.0)
    return weights / weights.sum()


def optimize_tangency(
    mean_returns: np.ndarray, covariance: np.ndarray, volatilities: np.ndarray
) -> np.ndarray:
    """Maximize the zero-risk-free-rate Sharpe ratio under long-only weights."""
    n_assets = len(mean_returns)

    def objective(weights: np.ndarray) -> float:
        variance = float(weights @ covariance @ weights)
        if variance <= 0:
            return 1e10
        return -float(weights @ mean_returns) / np.sqrt(variance)

    def gradient(weights: np.ndarray) -> np.ndarray:
        variance = float(weights @ covariance @ weights)
        portfolio_mean = float(weights @ mean_returns)
        return -mean_returns / np.sqrt(variance) + (
            portfolio_mean * (covariance @ weights) / variance**1.5
        )

    starts = [np.full(n_assets, 1 / n_assets)]
    starts.extend(np.eye(n_assets))
    inverse_volatility = 1 / volatilities
    starts.append(inverse_volatility / inverse_volatility.sum())
    candidates = [
        minimize(
            objective,
            start,
            jac=gradient,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_assets,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": OPTIMIZER_TOLERANCE, "maxiter": 3000},
        )
        for start in starts
    ]
    successful = [candidate for candidate in candidates if candidate.success]
    if not successful:
        messages = "; ".join(str(candidate.message) for candidate in candidates[:3])
        raise RuntimeError(f"Tangency optimization did not converge: {messages}")
    best = min(successful, key=lambda candidate: objective(candidate.x))
    return _simplex_result(best, "Tangency")


def optimize_minimum_variance(covariance: np.ndarray) -> np.ndarray:
    """Minimize variance under long-only weights summing to one."""
    n_assets = covariance.shape[0]
    result = minimize(
        lambda weights: float(weights @ covariance @ weights),
        np.full(n_assets, 1 / n_assets),
        jac=lambda weights: 2 * (covariance @ weights),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": OPTIMIZER_TOLERANCE, "maxiter": 3000},
    )
    return _simplex_result(result, "Minimum variance")


def optimize_most_diversified(
    covariance: np.ndarray, volatilities: np.ndarray
) -> np.ndarray:
    """Maximize the long-only portfolio diversification ratio."""
    n_assets = len(volatilities)

    def objective(weights: np.ndarray) -> float:
        variance = float(weights @ covariance @ weights)
        return -float(weights @ volatilities) / np.sqrt(variance)

    def gradient(weights: np.ndarray) -> np.ndarray:
        variance = float(weights @ covariance @ weights)
        numerator = float(weights @ volatilities)
        return -volatilities / np.sqrt(variance) + (
            numerator * (covariance @ weights) / variance**1.5
        )

    starts = [np.full(n_assets, 1 / n_assets)]
    starts.extend(np.eye(n_assets))
    starts.append(volatilities / volatilities.sum())
    candidates = [
        minimize(
            objective,
            start,
            jac=gradient,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_assets,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": OPTIMIZER_TOLERANCE, "maxiter": 3000},
        )
        for start in starts
    ]
    successful = [candidate for candidate in candidates if candidate.success]
    if not successful:
        raise RuntimeError("Most-diversified portfolio optimization did not converge.")
    best = min(successful, key=lambda candidate: objective(candidate.x))
    return _simplex_result(best, "Most diversified")


def optimize_equal_risk_contribution(covariance: np.ndarray) -> np.ndarray:
    """Solve the convex risk-budgeting equations for equal variance contribution."""
    n_assets = covariance.shape[0]
    scaled_covariance = covariance / np.mean(np.diag(covariance))
    budget = np.full(n_assets, 1 / n_assets)
    initial = 1 / np.sqrt(np.diag(scaled_covariance))

    def objective(unscaled_weights: np.ndarray) -> float:
        return float(
            0.5 * unscaled_weights @ scaled_covariance @ unscaled_weights
            - budget @ np.log(unscaled_weights)
        )

    def gradient(unscaled_weights: np.ndarray) -> np.ndarray:
        return scaled_covariance @ unscaled_weights - budget / unscaled_weights

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="L-BFGS-B",
        bounds=[(1e-10, None)] * n_assets,
        options={"ftol": OPTIMIZER_TOLERANCE, "gtol": 1e-10, "maxiter": 10000},
    )
    if not result.success:
        raise RuntimeError(f"Equal-risk-contribution optimization failed: {result.message}")
    weights = np.asarray(result.x, dtype=float)
    weights /= weights.sum()
    weights[np.abs(weights) < 1e-10] = 0.0
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise RuntimeError("Equal-risk-contribution optimization returned invalid weights.")
    return weights


def main() -> None:
    prices, metadata, shares = load_data()
    tickers = prices.columns.tolist()
    returns = prices.pct_change().dropna()
    estimation_returns = returns.loc[:ESTIMATION_END]
    if estimation_returns.empty or estimation_returns.index[-1] != ESTIMATION_END:
        raise ValueError("Could not form the estimation sample through June 2014.")

    groups = metadata["Major_Group"]
    companies = metadata["Company"]
    weights: dict[str, pd.Series] = {}
    inception: dict[str, str] = {}

    for portfolio_name, price_date, display_date in [
        (
            "i. Market cap: Jan 2024 shares proxy and Jan 2024 prices",
            "202401",
            "Jan 2024",
        ),
        (
            "ii. Market cap: Jan 2024 shares proxy and Jun 2014 prices",
            "201406",
            "Jun 2014",
        ),
    ]:
        market_caps = shares * prices.loc[price_date]
        weights[portfolio_name] = market_caps / market_caps.sum()
        inception[portfolio_name] = (
            f"{display_date} prices; {SHARE_SNAPSHOT_LABEL} proxy"
        )

    alphabetized = companies.sort_values(key=lambda series: series.str.casefold())
    alphabetical_low = alphabetized.index[:15]
    alphabetical_high = alphabetized.index[15:]
    alphabet_low_weights = pd.Series(0.0, index=tickers)
    alphabet_low_weights.loc[alphabetical_low] = 1 / 15
    alphabet_high_weights = pd.Series(0.0, index=tickers)
    alphabet_high_weights.loc[alphabetical_high] = 1 / 15
    weights["iii. Equal weight: alphabetically first 15 company names"] = (
        alphabet_low_weights
    )
    weights["iv. Equal weight: alphabetically last 15 company names"] = (
        alphabet_high_weights
    )
    inception[
        "iii. Equal weight: alphabetically first 15 company names"
    ] = "Fixed constituent portfolio"
    inception[
        "iv. Equal weight: alphabetically last 15 company names"
    ] = "Fixed constituent portfolio"
    inception["ix. Equal-budget major-group portfolio"] = (
        "Fixed major-group portfolio"
    )

    mean_returns = estimation_returns.mean().to_numpy()
    covariance = estimation_returns.cov().to_numpy()
    volatilities = estimation_returns.std(ddof=1).to_numpy()
    if not np.isfinite(covariance).all() or np.any(volatilities <= 0):
        raise ValueError("Estimation covariance contains invalid values.")

    weights["v. Long-only tangency portfolio"] = pd.Series(
        optimize_tangency(mean_returns, covariance, volatilities), index=tickers
    )
    weights["vi. Long-only minimum-variance portfolio"] = pd.Series(
        optimize_minimum_variance(covariance), index=tickers
    )
    inverse_volatility = 1 / volatilities
    weights["vii. Naive risk parity (inverse volatility)"] = pd.Series(
        inverse_volatility / inverse_volatility.sum(), index=tickers
    )
    weights["viii. Long-only most-diversified portfolio"] = pd.Series(
        optimize_most_diversified(covariance, volatilities), index=tickers
    )

    equal_group_weights = pd.Series(0.0, index=tickers)
    for group in groups.unique():
        members = groups.index[groups == group]
        equal_group_weights.loc[members] = 1 / (5 * len(members))
    weights["ix. Equal-budget major-group portfolio"] = equal_group_weights

    weights["x. Long-only equal-risk-contribution portfolio"] = pd.Series(
        optimize_equal_risk_contribution(covariance), index=tickers
    )
    for portfolio_name in list(weights)[4:8] + [list(weights)[9]]:
        inception[portfolio_name] = "Estimation through Jun 2014; effective Jul 2014"

    for portfolio_name, portfolio_weights in weights.items():
        if (portfolio_weights < -1e-9).any():
            raise RuntimeError(f"{portfolio_name} contains a short position.")
        if not np.isclose(portfolio_weights.sum(), 1.0, atol=1e-8):
            raise RuntimeError(f"{portfolio_name} weights do not sum to one.")

    wide_weights = pd.DataFrame(weights).reindex(tickers)
    wide_weights.index.name = "Ticker"
    wide_weights.to_csv(PROJECT_DIR / "part3_inception_weights.csv", float_format="%.8f")

    long_weights = wide_weights.reset_index().melt(
        id_vars="Ticker", var_name="Portfolio", value_name="Weight"
    )
    long_weights["Company"] = long_weights["Ticker"].map(companies)
    long_weights["Major_Group"] = long_weights["Ticker"].map(groups)
    long_weights["Inception_or_estimation"] = long_weights["Portfolio"].map(inception)
    long_weights.to_csv(
        PROJECT_DIR / "part3_inception_weights_long.csv",
        index=False,
        float_format="%.8f",
    )

    first15 = set(alphabetical_low)
    last15 = set(alphabetical_high)
    if first15 & last15 or len(first15 | last15) != 30:
        raise RuntimeError("Alphabetical portfolios do not partition the stocks.")

    group_contributions = {}
    for group in groups.unique():
        members = groups.index[groups == group]
        group_contributions[group] = float(
            weights["ix. Equal-budget major-group portfolio"].loc[members].sum()
        )
    if not np.allclose(list(group_contributions.values()), 0.2):
        raise RuntimeError("Equal-budget portfolio does not allocate 20% per group.")

    risk_weights = weights["x. Long-only equal-risk-contribution portfolio"].to_numpy()
    variance_contributions = risk_weights * (covariance @ risk_weights)
    variance_contribution_shares = variance_contributions / variance_contributions.sum()
    if not np.allclose(variance_contribution_shares, 1 / len(tickers), atol=2e-5):
        raise RuntimeError("Equal-risk-contribution target was not achieved.")

    print(f"Stocks: {len(tickers)}; prices: {prices.index[0]} to {prices.index[-1]}")
    print(
        f"Estimation returns through {estimation_returns.index[-1]}: "
        f"{len(estimation_returns)} months."
    )
    print(f"Available shares snapshot used: {SHARE_SNAPSHOT_LABEL}.")
    print("\nAlphabetical company-name sorts:")
    print("First 15: " + ", ".join(alphabetized.iloc[:15].tolist()))
    print("Last 15: " + ", ".join(alphabetized.iloc[15:].tolist()))
    print("\nEqual-budget group weights:")
    for group, group_weight in group_contributions.items():
        print(f"  {group}: {group_weight:.1%}")
    print(
        "\nEqual-risk contribution range: "
        f"{variance_contribution_shares.min():.4%} to "
        f"{variance_contribution_shares.max():.4%} per stock."
    )
    print("\nLargest weights in each portfolio:")
    for portfolio_name, portfolio_weights in weights.items():
        largest = portfolio_weights.nlargest(5)
        formatted = ", ".join(
            f"{ticker} {weight:.2%}" for ticker, weight in largest.items() if weight > 0
        )
        print(f"  {portfolio_name}: {formatted}")
    print(
        "\nFull inception weights saved to part3_inception_weights.csv "
        "and part3_inception_weights_long.csv."
    )

    plot_data = wide_weights.loc[:, list(weights)].T
    fig, axis = plt.subplots(figsize=(16, 8))
    image = axis.imshow(plot_data.to_numpy(), aspect="auto", cmap="YlGnBu")
    axis.set_yticks(range(len(plot_data.index)), labels=plot_data.index)
    axis.set_xticks(range(len(tickers)), labels=tickers, rotation=60, ha="right")
    axis.set_title("Inception Weights Across the Ten Portfolios")
    axis.set_xlabel("Dow Jones Industrial Average constituent")
    fig.colorbar(image, ax=axis, label="Portfolio weight")
    fig.tight_layout()
    fig.savefig(
        PROJECT_DIR / "part3_inception_weights.png", dpi=180, bbox_inches="tight"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
