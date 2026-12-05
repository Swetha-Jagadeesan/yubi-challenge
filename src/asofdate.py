
import duckdb
from pathlib import Path

INPUT = Path("data/processed/bond_features.parquet")
OUTPUT_DIR = Path("data/processed/asof")
OUTPUT = OUTPUT_DIR / "asof_snapshots_sample.parquet"

SAMPLE_BONDS = 500

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT}")

con = duckdb.connect()

schema = con.execute("""
    DESCRIBE
    SELECT * FROM read_parquet('data/processed/bond_features.parquet')
""").fetchdf()

print("\nCOMPLETE SOURCE DATASET SCHEMA:")
print(schema[["column_name", "column_type"]].to_string(index=False))

input_path = INPUT.resolve().as_posix().replace("'", "''")
output_path = OUTPUT.resolve().as_posix().replace("'", "''")

print("Inspecting processed dataset...")

schema = con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{input_path}')"
).fetchdf()

available_columns = schema["column_name"].tolist()

required_columns = [
    "cusip_id",
    "trade_date",
    "target_price"
]

missing = [c for c in required_columns if c not in available_columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

numeric_types = [
    "INTEGER", "BIGINT", "DOUBLE", "FLOAT", "DECIMAL",
    "SMALLINT", "TINYINT", "HUGEINT", "UBIGINT",
    "UINTEGER", "USMALLINT", "UTINYINT"
]

feature_columns = []

for _, row in schema.iterrows():
    col = row["column_name"]
    dtype = str(row["column_type"]).upper()

    if (
        any(dtype.startswith(t) for t in numeric_types)
        and col not in [
            "target_price",
            "target_change",
            "days_since_previous_trade"
        ]
        and not col.startswith("target_")
    ):
        feature_columns.append(col)

print(f"Available numeric features: {len(feature_columns)}")
print("\nFEATURE COLUMNS:")
for col in feature_columns:
    print(col)
feature_select = ", ".join(
    f'"{col}"' for col in feature_columns
)

print("\nLoading transaction history...")

con.execute(f"""
    CREATE TEMP TABLE trades AS
    SELECT
        cusip_id,
        CAST(trade_date AS DATE) AS trade_date,
        CAST(target_price AS DOUBLE) AS transaction_price,
        {feature_select}
    FROM read_parquet('{input_path}')
    WHERE cusip_id IS NOT NULL
      AND trade_date IS NOT NULL
      AND target_price IS NOT NULL
""")

trade_stats = con.execute("""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT cusip_id) AS total_bonds,
        MIN(trade_date) AS first_date,
        MAX(trade_date) AS last_date
    FROM trades
""").fetchone()

print(f"Transaction rows: {trade_stats[0]:,}")
print(f"Distinct bonds: {trade_stats[1]:,}")
print(f"First date: {trade_stats[2]}")
print(f"Last date: {trade_stats[3]}")

print(f"\nSelecting {SAMPLE_BONDS} bonds...")

con.execute(f"""
    CREATE TEMP TABLE selected_bonds AS
    SELECT
        cusip_id,
        MIN(trade_date) AS first_trade_date,
        MAX(trade_date) AS last_trade_date
    FROM trades
    GROUP BY cusip_id
    ORDER BY hash(cusip_id)
    LIMIT {SAMPLE_BONDS}
""")

selected_count = con.execute("""
    SELECT COUNT(*) FROM selected_bonds
""").fetchone()[0]

print(f"Selected bonds: {selected_count:,}")

print("\nCreating weekly Friday valuation dates...")

con.execute("""
    CREATE TEMP TABLE valuation_dates AS
    SELECT CAST(unnest AS DATE) AS valuation_date
    FROM UNNEST(
        generate_series(
            CAST(
                date_trunc(
                    'week',
                    (SELECT MIN(trade_date) FROM trades)
                ) + INTERVAL 4 DAY AS TIMESTAMP
            ),
            CAST(
                (SELECT MAX(trade_date) FROM trades) AS TIMESTAMP
            ),
            INTERVAL 7 DAY
        )
    )
""")

date_count = con.execute("""
    SELECT COUNT(*) FROM valuation_dates
""").fetchone()[0]

print(f"Weekly valuation dates: {date_count:,}")

print("\nCreating bond-date snapshots...")

con.execute("""
    CREATE TEMP TABLE snapshot_grid AS
    SELECT
        b.cusip_id,
        d.valuation_date
    FROM selected_bonds b
    CROSS JOIN valuation_dates d
    WHERE d.valuation_date >= b.first_trade_date
      AND d.valuation_date < b.last_trade_date
""")

snapshot_count = con.execute("""
    SELECT COUNT(*) FROM snapshot_grid
""").fetchone()[0]

print(f"Potential snapshots: {snapshot_count:,}")

print("\nFinding past and future transactions...")

past_features = ", ".join(
    f't."{col}" AS "{col}"'
    for col in feature_columns
)

query = f"""
    SELECT
        s.cusip_id,
        s.valuation_date,

        t.trade_date AS last_trade_date,

        date_diff(
            'day',
            t.trade_date,
            s.valuation_date
        ) AS days_since_last_trade,

        t.transaction_price AS last_observed_price,

        f.trade_date AS target_trade_date,
        f.transaction_price AS target_price,

        date_diff(
            'day',
            s.valuation_date,
            f.trade_date
        ) AS future_trade_days,

        {past_features}

    FROM snapshot_grid s

    ASOF LEFT JOIN trades t
        ON s.cusip_id = t.cusip_id
       AND s.valuation_date >= t.trade_date

    ASOF LEFT JOIN trades f
        ON s.cusip_id = f.cusip_id
       AND s.valuation_date < f.trade_date
"""

con.execute(f"""
    CREATE TEMP TABLE asof_snapshots AS
    {query}
""")

print("\nChecking snapshot quality...")

quality = con.execute("""
    SELECT
        COUNT(*) AS total_snapshots,

        COUNT(last_observed_price) AS snapshots_with_past_trade,

        COUNT(target_price) AS snapshots_with_future_trade,

        COUNT(*) FILTER (
            WHERE future_trade_days BETWEEN 1 AND 30
        ) AS future_within_30_days,

        COUNT(*) FILTER (
            WHERE future_trade_days BETWEEN 1 AND 60
        ) AS future_within_60_days,

        COUNT(*) FILTER (
            WHERE future_trade_days BETWEEN 1 AND 90
        ) AS future_within_90_days,

        MIN(days_since_last_trade) AS minimum_inactivity,

        MAX(days_since_last_trade) AS maximum_inactivity,

        MEDIAN(days_since_last_trade) AS median_inactivity,

        MEDIAN(future_trade_days) AS median_future_wait

    FROM asof_snapshots
""").fetchdf()

print("\nSNAPSHOT QUALITY")
print(quality.to_string(index=False))

print("\nFuture transaction coverage:")

total = quality.iloc[0]["total_snapshots"]

for days in [30, 60, 90]:

    count = quality.iloc[0][f"future_within_{days}_days"]

    percentage = count / total * 100 if total else 0

    print(
        f"Within {days} days: "
        f"{int(count):,} ({percentage:.2f}%)"
    )

print("\nChecking date relationships...")

leakage = con.execute("""
    SELECT COUNT(*)
    FROM asof_snapshots
    WHERE (
        last_trade_date > valuation_date
        OR target_trade_date <= valuation_date
        OR days_since_last_trade < 0
        OR future_trade_days <= 0
    )
""").fetchone()[0]

print(f"Invalid date relationships: {leakage:,}")

if leakage != 0:
    raise ValueError("Date validation failed.")

print("\nSaving sample dataset...")

con.execute(f"""
    COPY asof_snapshots
    TO '{output_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

print(f"\nSaved: {OUTPUT}")
print("\nSAVED DATASET COLUMNS:")
print(
    con.execute("""
        DESCRIBE
        SELECT * FROM asof_snapshots
    """).fetchdf()[["column_name", "column_type"]].to_string(index=False)
)

print("\nAS-OF DATASET PROTOTYPE COMPLETED")

con.close()
