"""Explore training-period Premier League market valuations without opening the test set."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "pl_market_value.csv"
PLOTS = ROOT / "plots" / "eda"
RESULTS = ROOT / "results" / "eda"

def main(data=DATA, plots=PLOTS, results=RESULTS):
    plots, results = Path(plots), Path(results)
    plots.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(data, parse_dates=["valuation_date"])
    df = full.loc[full["split"].eq("train")].copy()
    if df.empty:
        raise ValueError("No training rows found.")
    df["market_value_m"] = df["market_value_in_eur"] / 1_000_000
    df["age_years"] = np.floor(df["age"]).astype(int)
    print("Training rows:", len(df))
    print("Unique training players:", df.player_id.nunique())
    print("Training period:", df.valuation_date.min().date(), "to", df.valuation_date.max().date())
    print("\nMarket value summary (EUR millions):")
    print(df.market_value_m.describe().round(2).to_string())
    age = df.groupby("age_years").market_value_m.agg(["count", "mean", "median"])
    position = df.groupby("position").market_value_m.agg(["count", "mean", "median"])
    season = df.groupby("season_start").market_value_m.agg(["count", "mean", "median"])
    features = ["age", "height_in_cm", "appearances_365d", "minutes_played_365d",
                "goals_365d", "assists_365d", "yellow_cards_365d", "red_cards_365d",
                "goals_per90", "assists_per90", "yellow_cards_per90", "red_cards_per90"]
    corr = df[features + ["market_value_m"]].corr(method="spearman")["market_value_m"].drop("market_value_m")
    corr = corr.sort_values(ascending=False)
    age.to_csv(results / "value_by_age.csv")
    position.to_csv(results / "value_by_position.csv")
    season.to_csv(results / "value_by_season.csv")
    corr.rename("spearman_correlation").to_csv(results / "feature_correlations.csv")
    df[features + ["market_value_m"]].describe().to_csv(results / "summary_statistics.csv")
    df.isna().sum().rename("missing_count").to_csv(results / "missing_values.csv")

    print("\nValue by position (EUR millions):")
    print(position.round(2).to_string())
    print("\nValue by age (at least 30 valuation records):")
    print(age.loc[age["count"] >= 30].round(2).to_string())
    print("\nSpearman correlations with market value:")
    print(corr.round(3).to_string())

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(plots / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df.market_value_m, bins=40, edgecolor="white")
    ax.set(title="Distribution of player market values", xlabel="Market value (EUR millions)", ylabel="Valuation records")
    save(fig, "01_market_value_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    eligible = age.loc[age["count"] >= 30]
    ax.plot(eligible.index, eligible["mean"], marker="o", label="Mean")
    ax.plot(eligible.index, eligible["median"], marker="s", label="Median")
    ax.set(title="Market value by age (at least 30 records)", xlabel="Age (years)", ylabel="Market value (EUR millions)")
    ax.legend()
    save(fig, "02_value_by_age.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    position[["mean", "median"]].sort_values("median").plot.barh(ax=ax)
    ax.set(title="Market value by position", xlabel="Market value (EUR millions)", ylabel="Position")
    save(fig, "03_value_by_position.png")

    for feature, filename, label in [
        ("goals_365d", "04_goals_vs_value.png", "Goals in preceding 365 days"),
        ("assists_365d", "05_assists_vs_value.png", "Assists in preceding 365 days"),
        ("minutes_played_365d", "06_minutes_vs_value.png", "Minutes in preceding 365 days"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df[feature], df.market_value_m, alpha=.25, s=12)
        ax.set(title=f"{label} vs market value", xlabel=label, ylabel="Market value (EUR millions)")
        save(fig, filename)

    fig, ax = plt.subplots(figsize=(9, 6))
    corr.sort_values().plot.barh(ax=ax)
    ax.axvline(0, linewidth=.8)
    ax.set(xlim=(-1, 1), title="Spearman feature correlations with market value", xlabel="Rank correlation")
    save(fig, "07_feature_correlations.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(season.index, season["mean"], marker="o", label="Mean")
    ax.plot(season.index, season["median"], marker="s", label="Median")
    ax.set_xticks(season.index)
    ax.set(title="Historical nominal market values by season", xlabel="Season starting year", ylabel="Market value (EUR millions)")
    ax.legend()
    save(fig, "08_value_by_season.png")

    print("\nSaved 8 plots to:", plots)
    print("Saved 6 summary CSVs to:", results)
    print("Validation and test valuations were excluded from EDA.")

if __name__ == "__main__":
    main()
