
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

BASE = Path("data/processed/asof")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "last_observed_price",
    "days_since_last_trade",
    "previous_ytm",
    "previous_maturity",
    "previous_duration",
    "previous_convexity",
    "previous_credit_spread",
    "previous_trade_count",
    "previous_qvolume",
    "previous_dvolume",
    "previous_bid",
    "previous_ask",
    "previous_bond_age",
    "previous_amount",
    "market_yield_at_valuation",
    "market_rate_change_since_trade",
]

print("Loading datasets...")

train = pd.read_parquet(BASE / "train.parquet")
cal = pd.read_parquet(BASE / "calibration.parquet")
test = pd.read_parquet(BASE / "test.parquet")

print(f"Train: {len(train):,}")
print(f"Calibration: {len(cal):,}")
print(f"Test: {len(test):,}")

def prepare_target(df):
    return (
        df["target_adjusted_price"]
        - df["market_adjusted_baseline"]
    )

X_train = train[FEATURES]
X_cal = cal[FEATURES]
X_test = test[FEATURES]

y_train = prepare_target(train)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    XGBRegressor(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        objective="reg:squarederror",
        n_jobs=4,
        random_state=42
    )
)

print("\nTraining market-adjusted XGBoost...")
model.fit(X_train, y_train)

print("Generating predictions...")

cal_pred = (
    cal["market_adjusted_baseline"].to_numpy()
    + model.predict(X_cal)
)

test_pred = (
    test["market_adjusted_baseline"].to_numpy()
    + model.predict(X_test)
)

actual = test["target_adjusted_price"].to_numpy()
baseline = test["market_adjusted_baseline"].to_numpy()

def evaluate(name, prediction):
    mae = mean_absolute_error(actual, prediction)
    rmse = np.sqrt(mean_squared_error(actual, prediction))
    r2 = r2_score(actual, prediction)

    print(f"\n{name}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    return mae

print("\nTEST PERFORMANCE")

baseline_mae = evaluate("Market-adjusted baseline", baseline)
model_mae = evaluate("Market-adjusted XGBoost", test_pred)

print(
    f"\nMAE improvement: "
    f"{(baseline_mae-model_mae)/baseline_mae*100:.2f}%"
)

print("\nCalibrating prediction intervals...")

cal_residuals = np.abs(
    cal["target_adjusted_price"].to_numpy() - cal_pred
)

def conformal_quantile(values, coverage):
    values = np.sort(values)
    rank = min(
        len(values),
        int(np.ceil((len(values) + 1) * coverage))
    )
    return values[rank - 1]

q90 = conformal_quantile(cal_residuals, 0.90)
q95 = conformal_quantile(cal_residuals, 0.95)

for name, q in [("90%", q90), ("95%", q95)]:
    lower = test_pred - q
    upper = test_pred + q

    coverage = np.mean(
        (actual >= lower) & (actual <= upper)
    )

    print(f"\n{name} PREDICTION INTERVAL")
    print(f"Radius: {q:.4f}")
    print(f"Test coverage: {coverage:.4f}")
    print(f"Average width: {2*q:.4f}")

joblib.dump(model, MODEL_DIR / "bondiq_model.joblib")

predictions = test[
    [
        "cusip_id",
        "valuation_date",
        "last_trade_date",
        "days_since_last_trade",
        "last_observed_price",
        "market_adjusted_baseline",
        "target_adjusted_price",
        "target_trade_date"
    ]
].copy()

predictions["predicted_price"] = test_pred
predictions["lower_90"] = test_pred - q90
predictions["upper_90"] = test_pred + q90
predictions["lower_95"] = test_pred - q95
predictions["upper_95"] = test_pred + q95

predictions.to_csv(
    MODEL_DIR / "test_predictions.csv",
    index=False
)

print("\nMODEL SAVED")
print("models/bondiq_model.joblib")
print("models/test_predictions.csv")
print("\nCOMPLETED")
