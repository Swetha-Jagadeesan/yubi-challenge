
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

INPUT = Path("data/processed/model_results/validation_predictions.csv")
OUTPUT = Path("data/processed/model_results/liquidity_error_analysis.csv")

df = pd.read_csv(INPUT)

required = [
    "actual_price",
    "baseline_price",
    "xgboost_price",
    "xgboost_no_liquidity_price",
    "previous_trade_count",
    "previous_dvolume"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

if len(df) == 0:
    raise ValueError("No valid observations available for analysis.")

numeric_columns = [
    "actual_price",
    "baseline_price",
    "xgboost_price",
    "xgboost_no_liquidity_price",
    "previous_trade_count",
    "previous_dvolume"
]

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

df = df.dropna(subset=numeric_columns).copy()

if len(df) < 3:
    raise ValueError("Not enough observations to create three liquidity groups.")

trade_rank = df["previous_trade_count"].rank(pct=True)
volume_rank = df["previous_dvolume"].rank(pct=True)

df["liquidity_score"] = (trade_rank + volume_rank) / 2

df["liquidity_group"] = pd.qcut(
    df["liquidity_score"].rank(method="first"),
    q=3,
    labels=["Low", "Medium", "High"]
)

models = {
    "Previous Price Baseline": "baseline_price",
    "XGBoost All Features": "xgboost_price",
    "XGBoost Without Liquidity": "xgboost_no_liquidity_price"
}

results = []

for group in ["Low", "Medium", "High"]:

    subset = df[df["liquidity_group"] == group]

    actual = subset["actual_price"]

    for model_name, prediction_column in models.items():

        predicted = subset[prediction_column]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))

        results.append({
            "liquidity_group": group,
            "model": model_name,
            "observations": len(subset),
            "MAE": mae,
            "RMSE": rmse
        })

results_df = pd.DataFrame(results)

print("\nVALIDATION OBSERVATIONS")
print(f"Total observations: {len(df)}")

print("\nLIQUIDITY GROUP SIZES")
print(df["liquidity_group"].value_counts().sort_index())

print("\nLIQUIDITY-WISE MODEL PERFORMANCE")
print(results_df.to_string(index=False))

print("\nMODEL IMPROVEMENT BY LIQUIDITY GROUP")

for group in ["Low", "Medium", "High"]:

    subset = results_df[
        results_df["liquidity_group"] == group
    ]

    baseline_mae = subset.loc[
        subset["model"] == "Previous Price Baseline", "MAE"
    ].iloc[0]

    xgb_mae = subset.loc[
        subset["model"] == "XGBoost All Features", "MAE"
    ].iloc[0]

    no_liquidity_mae = subset.loc[
        subset["model"] == "XGBoost Without Liquidity", "MAE"
    ].iloc[0]

    baseline_improvement = (
        (baseline_mae - xgb_mae) / baseline_mae
    ) * 100

    liquidity_improvement = (
        (no_liquidity_mae - xgb_mae) / no_liquidity_mae
    ) * 100

    print(f"\n{group} Liquidity")
    print(f"Improvement over baseline: {baseline_improvement:.2f}%")
    print(f"Improvement from liquidity features: {liquidity_improvement:.2f}%")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT, index=False)

print(f"\nResults saved to: {OUTPUT}")
