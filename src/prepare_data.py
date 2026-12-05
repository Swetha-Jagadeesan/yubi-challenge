import os
import duckdb
import pyarrow.parquet as pq

RAW_PATH = "data/raw/osbap_2017_2025.parquet"
OUTPUT_PATH = "data/processed/bond_features.parquet"

os.makedirs("data/processed", exist_ok=True)

available = pq.ParquetFile(RAW_PATH).schema.names

required = [
    "cusip_id", "trd_exctn_dt", "pr",
    "ytm", "bond_maturity", "mod_dur",
    "convexity", "credit_spread", "trade_count",
    "qvolume", "dvolume", "prc_bid", "prc_ask",
    "bond_age", "bond_amt_outstanding"
]

missing = [c for c in required if c not in available]

if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

con = duckdb.connect()

raw = RAW_PATH.replace("\\", "/")
output = OUTPUT_PATH.replace("\\", "/")

con.execute(f"""
CREATE OR REPLACE TEMP TABLE base AS
SELECT DISTINCT
    CAST(cusip_id AS VARCHAR) AS cusip_id,
    CAST(trd_exctn_dt AS DATE) AS trade_date,
    TRY_CAST(pr AS DOUBLE) AS price,
    TRY_CAST(ytm AS DOUBLE) AS ytm,
    TRY_CAST(bond_maturity AS DOUBLE) AS bond_maturity,
    TRY_CAST(mod_dur AS DOUBLE) AS mod_dur,
    TRY_CAST(convexity AS DOUBLE) AS convexity,
    TRY_CAST(credit_spread AS DOUBLE) AS credit_spread,
    TRY_CAST(trade_count AS DOUBLE) AS trade_count,
    TRY_CAST(qvolume AS DOUBLE) AS qvolume,
    TRY_CAST(dvolume AS DOUBLE) AS dvolume,
    TRY_CAST(prc_bid AS DOUBLE) AS bid,
    TRY_CAST(prc_ask AS DOUBLE) AS ask,
    TRY_CAST(bond_age AS DOUBLE) AS bond_age,
    TRY_CAST(bond_amt_outstanding AS DOUBLE) AS amount_outstanding
FROM read_parquet('{raw}')
WHERE cusip_id IS NOT NULL
  AND trd_exctn_dt IS NOT NULL
  AND TRY_CAST(pr AS DOUBLE) > 0
""")

con.execute("""
CREATE OR REPLACE TEMP TABLE historical AS
SELECT *,
    LAG(trade_date) OVER w AS previous_date,
    LAG(price) OVER w AS previous_price,
    LAG(ytm) OVER w AS previous_ytm,
    LAG(bond_maturity) OVER w AS previous_maturity,
    LAG(mod_dur) OVER w AS previous_duration,
    LAG(convexity) OVER w AS previous_convexity,
    LAG(credit_spread) OVER w AS previous_credit_spread,
    LAG(trade_count) OVER w AS previous_trade_count,
    LAG(qvolume) OVER w AS previous_qvolume,
    LAG(dvolume) OVER w AS previous_dvolume,
    LAG(bid) OVER w AS previous_bid,
    LAG(ask) OVER w AS previous_ask,
    LAG(bond_age) OVER w AS previous_bond_age,
    LAG(amount_outstanding) OVER w AS previous_amount
FROM base
WINDOW w AS (
    PARTITION BY cusip_id
    ORDER BY trade_date
)
""")

con.execute(f"""
COPY (
    SELECT
        cusip_id,
        trade_date,
        price AS target_price,
        DATE_DIFF('day', previous_date, trade_date)
            AS days_since_previous_trade,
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
    FROM historical
    WHERE previous_date IS NOT NULL
      AND previous_price IS NOT NULL
      AND trade_date > previous_date
) TO '{output}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")

result = con.execute(f"""
SELECT
    COUNT(*) AS rows,
    COUNT(DISTINCT cusip_id) AS bonds,
    MIN(trade_date) AS first_date,
    MAX(trade_date) AS last_date
FROM read_parquet('{output}')
""").df()

print(result)
print("Prepared dataset saved:", OUTPUT_PATH)

con.close()