
import os
import duckdb

SOURCE = "data/processed/bond_features.parquet"
OUTPUT_DIR = "data/processed/splits"

os.makedirs(OUTPUT_DIR, exist_ok=True)

con = duckdb.connect()

print("Reading source dataset once...", flush=True)

con.execute(f"""
    CREATE TEMP TABLE bonds AS
    SELECT *
    FROM read_parquet('{SOURCE}')
""")

print("Source loaded. Creating splits...", flush=True)

splits = {
    "train": "trade_date < DATE '2024-01-01'",
    "calibration": (
        "trade_date >= DATE '2024-01-01' "
        "AND trade_date < DATE '2025-01-01'"
    ),
    "test": (
        "trade_date >= DATE '2025-01-01' "
        "AND trade_date < DATE '2026-01-01'"
    )
}

for name, condition in splits.items():
    output = f"{OUTPUT_DIR}/{name}.parquet"

    print(f"Creating {name}...", flush=True)

    con.execute(f"""
        COPY (
            SELECT *
            FROM bonds
            WHERE {condition}
        )
        TO '{output}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    count = con.execute(f"""
        SELECT COUNT(*)
        FROM bonds
        WHERE {condition}
    """).fetchone()[0]

    print(f"{name}: {count:,} rows", flush=True)

con.close()
print("All splits completed.", flush=True)
