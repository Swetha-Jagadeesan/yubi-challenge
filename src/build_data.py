
from pathlib import Path
import pandas as pd
import duckdb

SOURCE = "data/processed/bond_features.parquet"
OUT = Path("data/processed/asof")
OUT.mkdir(parents=True, exist_ok=True)

print("Downloading public market data from FRED...")

url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS5,DGS10,DBAA"
market = pd.read_csv(url, na_values=".")

market.columns = ["date", "dgs5", "dgs10", "dbaa"]
market["date"] = pd.to_datetime(market["date"]).dt.date

for col in ["dgs5", "dgs10", "dbaa"]:
    market[col] = pd.to_numeric(market[col], errors="coerce")

market = market.dropna().sort_values("date")
market["market_yield"] = (
    market["dgs5"] + market["dbaa"] - market["dgs10"]
) / 100

market = market[["date", "market_yield"]].dropna()

if market.empty:
    raise RuntimeError("FRED market data download failed.")

market.to_parquet(OUT / "market_data.parquet", index=False)

print(f"Market observations: {len(market):,}")

con = duckdb.connect()
con.execute("SET memory_limit='8GB'")
con.execute("SET threads=4")

con.register("market_df", market)

con.execute("""
CREATE TEMP TABLE market AS
SELECT
    CAST(date AS DATE) AS market_date,
    market_yield
FROM market_df
ORDER BY date
""")

print("Loading bond transactions...")

con.execute(f"""
CREATE TEMP TABLE trades AS
SELECT *
FROM read_parquet('{SOURCE}')
WHERE target_price IS NOT NULL
""")

print("Creating weekly valuation dates...")

con.execute("""
CREATE TEMP TABLE dates AS
SELECT CAST(unnest AS DATE) AS valuation_date
FROM UNNEST(generate_series(
    CAST(date_trunc('week', (SELECT MIN(trade_date) FROM trades))
         + INTERVAL 4 DAY AS TIMESTAMP),
    CAST((SELECT MAX(trade_date) FROM trades) AS TIMESTAMP),
    INTERVAL 7 DAY
))
""")

print("Creating valuation snapshots...")

con.execute("""
CREATE TEMP TABLE snapshots AS
SELECT t.cusip_id, d.valuation_date
FROM (SELECT DISTINCT cusip_id FROM trades) t
CROSS JOIN dates d
WHERE d.valuation_date >= (
    SELECT MIN(x.trade_date)
    FROM trades x WHERE x.cusip_id = t.cusip_id
)
AND d.valuation_date < (
    SELECT MAX(x.trade_date)
    FROM trades x WHERE x.cusip_id = t.cusip_id
)
""")

print("Matching historical transactions and market data...")

output = OUT / "asof_full.parquet"

con.execute(f"""
COPY (
    SELECT
        s.cusip_id,
        s.valuation_date,

        p.trade_date AS last_trade_date,

        date_diff(
            'day', p.trade_date, s.valuation_date
        ) AS days_since_last_trade,

        p.target_price AS last_observed_price,

        f.trade_date AS target_trade_date,
        f.target_price,
        date_diff(
            'day', s.valuation_date, f.trade_date
        ) AS future_trade_days,

        p.previous_price,
        p.previous_ytm,
        p.previous_maturity,
        p.previous_duration,
        p.previous_convexity,
        p.previous_credit_spread,
        p.previous_trade_count,
        p.previous_qvolume,
        p.previous_dvolume,
        p.previous_bid,
        p.previous_ask,
        p.previous_bond_age,
        p.previous_amount,

        m0.market_yield AS market_yield_at_last_trade,
        m1.market_yield AS market_yield_at_valuation,
        m2.market_yield AS market_yield_at_target,

        (
            m1.market_yield - m0.market_yield
        ) AS market_rate_change_since_trade,

        (
            m2.market_yield - m1.market_yield
        ) AS market_rate_change_to_target,

        p.target_price *
        (
            1
            - p.previous_duration *
                (m1.market_yield - m0.market_yield)
            + 0.5 * COALESCE(p.previous_convexity, 0) *
                POWER(m1.market_yield - m0.market_yield, 2)
        ) AS market_adjusted_baseline,

        f.target_price /
        (
            1
            - p.previous_duration *
                (m2.market_yield - m1.market_yield)
            + 0.5 * COALESCE(p.previous_convexity, 0) *
                POWER(m2.market_yield - m1.market_yield, 2)
        ) AS target_adjusted_price

    FROM snapshots s

    ASOF LEFT JOIN trades p
        ON s.cusip_id = p.cusip_id
        AND s.valuation_date >= p.trade_date

    ASOF LEFT JOIN trades f
        ON s.cusip_id = f.cusip_id
        AND s.valuation_date < f.trade_date

    ASOF LEFT JOIN market m0
        ON p.trade_date >= m0.market_date

    ASOF LEFT JOIN market m1
        ON s.valuation_date >= m1.market_date

    ASOF LEFT JOIN market m2
        ON f.trade_date >= m2.market_date

    WHERE p.target_price IS NOT NULL
      AND f.target_price IS NOT NULL
      AND p.previous_duration > 0
      AND p.previous_duration < 50
      AND date_diff('day', s.valuation_date, f.trade_date)
          BETWEEN 1 AND 30
      AND m0.market_yield IS NOT NULL
      AND m1.market_yield IS NOT NULL
      AND m2.market_yield IS NOT NULL
      AND (
          1
          - p.previous_duration *
              (m1.market_yield - m0.market_yield)
          + 0.5 * COALESCE(p.previous_convexity, 0) *
              POWER(m1.market_yield - m0.market_yield, 2)
      ) > 0
      AND (
          1
          - p.previous_duration *
              (m2.market_yield - m1.market_yield)
          + 0.5 * COALESCE(p.previous_convexity, 0) *
              POWER(m2.market_yield - m1.market_yield, 2)
      ) > 0

) TO '{output.as_posix()}' (FORMAT PARQUET)
""")

print("Creating chronological splits...")

splits = {
    "train": ("2017-01-01", "2023-11-30"),
    "calibration": ("2024-01-01", "2024-11-30"),
    "test": ("2025-01-01", "2025-10-31"),
}

for name, (start, end) in splits.items():
    path = OUT / f"{name}.parquet"

    con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{output.as_posix()}')
        WHERE valuation_date BETWEEN DATE '{start}' AND DATE '{end}'
    ) TO '{path.as_posix()}' (FORMAT PARQUET)
    """)

    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{path.as_posix()}')"
    ).fetchone()[0]

    print(f"{name}: {count:,} rows")

print("\nAS-OF MARKET-ADJUSTED DATASET COMPLETED")
con.close()
