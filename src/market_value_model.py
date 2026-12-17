"""TransferIQ Phase 8: chronological market-value model comparison.

Run from project root: python src/market_value_model.py
Inputs: pl_market_value_enriched.csv (original file is never modified).
Only train and validation rows are used. The final test set is not scored.
All monetary targets and metrics are in EUR millions except R2.
"""
from pathlib import Path
import os
# Set limits before importing numerical libraries.
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "2"

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "pl_market_value_enriched.csv"
RESULTS = ROOT / "results" / "market_value"
MODELS = ROOT / "models"
SEED = 42
THREADS = 2
TARGET = "market_value_in_eur"

CAT = ["position", "foot", "club"]
BASIC = ["age", "height_in_cm", "season_start", "appearances_365d",
         "minutes_played_365d", "goals_365d", "assists_365d",
         "yellow_cards_365d", "red_cards_365d", "goals_per90",
         "assists_per90", "yellow_cards_per90", "red_cards_per90"]

# Explicit allowlist: no identifiers, target, availability flags or quality fields.
ADV_COUNTS = ["passes", "successful_passes", "long_balls", "successful_long_balls",
              "duels_won", "duels_lost", "aerial_won", "aerial_lost",
              "tackles", "tackles_won", "interceptions", "clearances", "blocks",
              "recoveries", "shots", "shots_on_target", "big_chances_created",
              "big_chances_missed", "shot_assists", "dribbles_won",
              "dribble_attempts", "touches", "errors_leading_to_goal"]
ADV_RATE = ["passes", "successful_passes", "duels_won", "aerial_won", "tackles",
            "interceptions", "clearances", "blocks", "recoveries", "shots",
            "shots_on_target", "big_chances_created", "shot_assists",
            "dribbles_won", "touches"]
ADV_PCT = ["pass_accuracy", "long_ball_accuracy", "tackle_success",
           "shot_accuracy", "dribble_success", "duel_success", "aerial_success"]
ADV = (["opta_minutes_365d"] + [f"opta_{x}_365d" for x in ADV_COUNTS] +
       [f"opta_{x}_per90" for x in ADV_RATE] +
       [f"opta_{x}_pct" for x in ADV_PCT])
GK = ["opta_gk_minutes_365d"] + [
    f"opta_gk_{stat}_{suffix}"
    for stat in ["saves", "clean_sheets", "goals_conceded"]
    for suffix in ["365d", "per90"]
]

def preprocess(advanced):
    numeric = BASIC + (ADV if advanced else [])
    # Median is learned exclusively from training data. Missing indicators
    # distinguish undefined ratios from observed measurements.
    transformers = [
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT),
    ]
    if advanced:
        # A missing goalkeeper statistic is not an average goalkeeper performance.
        # Zero is a placeholder only, accompanied by an explicit missing indicator.
        transformers.append(("goalkeeper", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=0,
                                     add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), GK))
    return ColumnTransformer(transformers, remainder="drop")

def candidates():
    """Fixed initial configurations; no test-set tuning."""
    yield "Median", "raw", DummyRegressor(strategy="median")
    for transform in ("raw", "log1p"):
        yield "Ridge", transform, Ridge(alpha=10.0)
        yield "DecisionTree", transform, DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=12, random_state=SEED)
        yield "RandomForest", transform, RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=4,
            max_features=0.8, n_jobs=THREADS, random_state=SEED)
        yield "XGBoost", transform, XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5,
            objective="reg:squarederror", tree_method="hist",
            n_jobs=THREADS, random_state=SEED, verbosity=0)
        yield "HistGradientBoosting", transform, HistGradientBoostingRegressor(
            max_iter=200, max_leaf_nodes=20, learning_rate=0.05,
            l2_regularization=5, min_samples_leaf=15, early_stopping=False,
            random_state=SEED)

def make_model(estimator, transform, advanced):
    if transform == "log1p":
        estimator = TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("preprocessing", preprocess(advanced)), ("regression", estimator)])

def score(y, pred):
    return {
        "mae_eur_m": float(mean_absolute_error(y, pred)),
        "rmse_eur_m": float(np.sqrt(mean_squared_error(y, pred))),
        "median_ae_eur_m": float(median_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }

def load_data():
    required = ["player_id", "name", "valuation_date", "split", TARGET,
                "advanced_available", *CAT, *BASIC, *ADV, *GK]
    # Only these fields are read; diagnostics are not predictors.
    df = pd.read_csv(DATA, usecols=required, dtype={"player_id": "string"})
    # Remove test records immediately; never use them to fit, tune or score.
    df = df[df["split"].isin(["train", "validation"])].copy()
    df["valuation_date"] = pd.to_datetime(df["valuation_date"], errors="raise")
    if df.duplicated(["player_id", "valuation_date"]).any():
        raise ValueError("Duplicate valuation keys.")
    if not df.loc[df.split.eq("train"), "valuation_date"].max() < df.loc[df.split.eq("validation"), "valuation_date"].min():
        raise ValueError("Train and validation dates overlap or are missing.")
    if df["advanced_available"].isna().any():
        raise ValueError("Missing advanced_available flags.")
    flags = df["advanced_available"].astype(str).str.lower()
    if not flags.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Unexpected advanced_available values.")
    df["advanced_available"] = flags.isin(["true", "1"])
    for col in [TARGET, *BASIC, *ADV, *GK]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if df[TARGET].isna().any() or df[TARGET].le(0).any():
        raise ValueError("Invalid target values.")
    # Ensure sklearn sees ordinary np.nan, not pandas nullable string sentinels.
    for col in CAT:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df

def run_experiment(df, cohort, advanced, results):
    features = CAT + BASIC + (ADV + GK if advanced else [])
    train = df[df.split.eq("train")]
    val = df[df.split.eq("validation")]
    if len(train) < 2 or len(val) < 2:
        raise ValueError(f"Insufficient records for {cohort}")
    X_train, X_val = train[features], val[features]
    y_train, y_val = train[TARGET] / 1e6, val[TARGET] / 1e6
    print(f"\n=== {cohort}: {len(train):,} train, {len(val):,} validation, {len(features)} input columns ===", flush=True)
    best = None
    for name, transform, estimator in candidates():
        start = time.perf_counter()
        model = make_model(estimator, transform, advanced)
        model.fit(X_train, y_train)
        pred = np.maximum(model.predict(X_val), 0.0)
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite predictions from {name}")
        row = {"experiment": cohort, "model": name, "target_transform": transform,
               "train_rows": len(train), "validation_rows": len(val),
               "input_columns": len(features), **score(y_val, pred),
               "seconds": round(time.perf_counter() - start, 2)}
        results.append(row)
        print(f"{name:13} {transform:5} MAE={row['mae_eur_m']:.3f}M  "
              f"RMSE={row['rmse_eur_m']:.3f}M  R2={row['r2']:.4f}", flush=True)
        # Choose using validation MAE, then RMSE as a deterministic tie-break.
        key = (row["mae_eur_m"], row["rmse_eur_m"])
        if best is None or key < best[0]:
            best = (key, row, model, pred)
    _, row, model, pred = best
    joblib.dump(model, MODELS / f"validation_{cohort}.joblib", compress=3)
    out = val[["player_id", "name", "valuation_date", TARGET]].copy()
    out["predicted_value_eur"] = pred * 1e6
    out["absolute_error_eur"] = (out[TARGET] - out["predicted_value_eur"]).abs()
    out.to_csv(RESULTS / f"validation_predictions_{cohort}.csv", index=False)
    return row

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_data()
    common = df[df.advanced_available].copy()
    results = []
    winners = []
    # Full baseline measures the larger basic-data population.
    winners.append(run_experiment(df, "basic_full", False, results))
    # Both common experiments use exactly the same rows in BOTH splits.
    winners.append(run_experiment(common, "basic_common", False, results))
    winners.append(run_experiment(common, "advanced_common", True, results))
    table = pd.DataFrame(results).sort_values(["experiment", "mae_eur_m", "rmse_eur_m"])
    table.to_csv(RESULTS / "validation_model_comparison.csv", index=False)
    best = pd.DataFrame(winners)
    best.to_csv(RESULTS / "validation_winners.csv", index=False)
    print("\n=== VALIDATION WINNERS (NOT FINAL TEST RESULTS) ===")
    print(best[["experiment", "model", "target_transform", "mae_eur_m", "rmse_eur_m", "median_ae_eur_m", "r2"]].round(4).to_string(index=False))
    basic, adv = winners[1], winners[2]
    delta = basic["mae_eur_m"] - adv["mae_eur_m"]
    print(f"\nCommon-cohort MAE improvement (basic minus advanced): EUR {delta:.3f}M")
    if basic["mae_eur_m"] > 0:
        print(f"Relative improvement: {100*delta/basic['mae_eur_m']:.2f}%")
    # Also compare fixed algorithm/transform pairs to isolate feature effects.
    keys = ["model", "target_transform"]
    b = table[table.experiment.eq("basic_common")][keys + ["mae_eur_m"]]
    a = table[table.experiment.eq("advanced_common")][keys + ["mae_eur_m"]]
    paired = b.merge(a, on=keys, suffixes=("_basic", "_advanced"), validate="one_to_one")
    paired["mae_improvement_eur_m"] = paired.mae_eur_m_basic - paired.mae_eur_m_advanced
    paired.to_csv(RESULTS / "paired_feature_comparison.csv", index=False)
    with (RESULTS / "validation_selection.json").open("w", encoding="utf-8") as f:
        json.dump({"target_unit": "EUR millions", "selection_metric": "validation MAE",
                   "test_evaluated": False, "winners": winners,
                   "basic_features": CAT + BASIC,
                   "advanced_features": CAT + BASIC + ADV + GK}, f, indent=2)
    print("\nSaved reports:", RESULTS)
    print("Saved training-only validation models:", MODELS)
    print("Final test set untouched for model fitting, selection and evaluation.")

if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        main()
