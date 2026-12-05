
import duckdb
from pathlib import Path

DATA = Path("data/processed/splits/train.parquet")
OUTPUT_DIR = Path("data/processed/engineered")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "train_features.parquet"

con = duckdb.connect()

query = f"""
WITH base AS (
    SELECT
        cusip_id,
        trade_date,
        target_price,
        previous_price,
        previous_ytm,
        previous_maturity,
        previous_duration,
        previous_convexity,
        previous_credit_spread,
        previous_trade_count,
        previous_qvolume,
        previous_dvolume,
        previous_bid,
        previous_ask,
        previous_bond_age,
        previous_amount
    FROM read_parquet('{DATA.as_posix()}')
),
lagged AS (
    SELECT
        *,
        LAG(previous_price, 1) OVER w AS price_lag_1,
        LAG(previous_price, 5) OVER w AS price_lag_5,
        LAG(previous_ytm, 1) OVER w AS ytm_lag_1,
        LAG(previous_credit_spread, 1) OVER w AS spread_lag_1
    FROM base
    WINDOW w AS (
        PARTITION BY cusip_id
        ORDER BY trade_date
    )
),
changes AS (
    SELECT
        *,
        previous_price - price_lag_1 AS price_change_1,
        previous_price / NULLIF(price_lag_1, 0) - 1 AS price_return_1,
        previous_price / NULLIF(price_lag_5, 0) - 1 AS price_return_5,
        previous_ytm - ytm_lag_1 AS yield_change_1,
        previous_credit_spread - spread_lag_1 AS credit_spread_change_1
    FROM lagged
),
rolling AS (
    SELECT
        *,
        AVG(price_return_1) OVER w5 AS price_return_mean_5,
        STDDEV_SAMP(price_return_1) OVER w5 AS price_volatility_5,
        STDDEV_SAMP(price_return_1) OVER w20 AS price_volatility_20,
        AVG(previous_trade_count) OVER w5 AS trade_count_avg_5,
        AVG(previous_trade_count) OVER w20 AS trade_count_avg_20,
        SUM(previous_trade_count) OVER w20 AS trade_count_sum_20,
        AVG(previous_dvolume) OVER w5 AS dollar_volume_avg_5,
        AVG(previous_dvolume) OVER w20 AS dollar_volume_avg_20,
        SUM(previous_dvolume) OVER w20 AS dollar_volume_sum_20,
        AVG(previous_qvolume) OVER w20 AS quantity_volume_avg_20,
        AVG(previous_ytm) OVER w5 AS yield_avg_5,
        AVG(previous_credit_spread) OVER w5 AS credit_spread_avg_5
    FROM changes
    WINDOW
        w5 AS (
            PARTITION BY cusip_id
            ORDER BY trade_date
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ),
        w20 AS (
            PARTITION BY cusip_id
            ORDER BY trade_date
            ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        )
),
engineered AS (
    SELECT
        *,
        target_price - previous_price AS target_change,
        previous_price - 100 AS price_vs_par,
        previous_duration / NULLIF(previous_maturity, 0)
            AS duration_maturity_ratio,
        previous_ytm * previous_duration
            AS yield_duration_exposure,
        previous_credit_spread * previous_duration
            AS spread_duration_exposure,
        LN(1 + previous_trade_count) AS log_trade_count,
        LN(1 + previous_dvolume) AS log_dollar_volume,
        LN(1 + previous_qvolume) AS log_quantity_volume,
        previous_ask - previous_bid AS bid_ask_spread,
        (previous_ask - previous_bid) /
            NULLIF((previous_ask + previous_bid) / 2, 0)
            AS relative_spread,
        (previous_ask + previous_bid) / 2 AS mid_price,
        previous_price -
            (previous_ask + previous_bid) / 2 AS price_mid_deviation,
        CASE WHEN previous_bid IS NULL THEN 1 ELSE 0 END
            AS missing_bid,
        CASE WHEN previous_ask IS NULL THEN 1 ELSE 0 END
            AS missing_ask
    FROM rolling
)
SELECT
    cusip_id,
    trade_date,
    target_price,
    previous_price,
    target_change,
    previous_maturity,
    previous_duration,
    previous_convexity,
    previous_bond_age,
    previous_amount,
    previous_ytm,
    previous_credit_spread,
    price_vs_par,
    duration_maturity_ratio,
    yield_duration_exposure,
    spread_duration_exposure,
    yield_change_1,
    yield_avg_5,
    credit_spread_change_1,
    credit_spread_avg_5,
    previous_trade_count,
    previous_qvolume,
    previous_dvolume,
    previous_bid,
    previous_ask,
    bid_ask_spread,
    relative_spread,
    mid_price,
    price_mid_deviation,
    missing_bid,
    missing_ask,
    log_trade_count,
    log_dollar_volume,
    log_quantity_volume,
    price_change_1,
    price_return_1,
    price_return_5,
    price_return_mean_5,
    price_volatility_5,
    price_volatility_20,
    trade_count_avg_5,
    trade_count_avg_20,
    trade_count_sum_20,
    dollar_volume_avg_5,
    dollar_volume_avg_20,
    dollar_volume_sum_20,
    quantity_volume_avg_20
FROM engineered
"""

print("Starting feature engineering...")
print("Input:", DATA)
print("Output:", OUTPUT)

con.execute(
    f"COPY ({query}) TO '{OUTPUT.as_posix()}' "
    "(FORMAT PARQUET, COMPRESSION ZSTD)"
)

result = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{OUTPUT.as_posix()}')"
).fetchone()[0]

print("\nFeature engineering completed.")
print("Rows:", result)
print("Output:", OUTPUT)

con.close()
