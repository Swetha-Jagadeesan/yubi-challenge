
import os
import duckdb

SPLIT_DIR = "data/processed/splits"

files = {
    "train": f"{SPLIT_DIR}/train.parquet",
    "calibration": f"{SPLIT_DIR}/calibration.parquet",
    "test": f"{SPLIT_DIR}/test.parquet",
}

con = duckdb.connect()

for name, path in files.items():

    if not os.path.exists(path):
        print(f"ERROR: {name} file is missing: {path}")
        continue

    result = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT cusip_id) AS bonds,
            MIN(trade_date) AS first_date,
            MAX(trade_date) AS last_date,
            COUNT(*) - COUNT(cusip_id) AS missing_cusip,
            COUNT(*) - COUNT(trade_date) AS missing_date
        FROM read_parquet('{path}')
    """).fetchone()

    print(f"{name.upper()}")
    print("Rows:", f"{result[0]:,}")
    print("Distinct bonds:", f"{result[1]:,}")
    print("Date range:", result[2], "to", result[3])
    print("Missing CUSIP:", result[4])
    print("Missing dates:", result[5])

    duplicates = con.execute(f"""
        SELECT COUNT(*)
        FROM (
            SELECT cusip_id, trade_date
            FROM read_parquet('{path}')
            GROUP BY cusip_id, trade_date
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print("Duplicate bond-date groups:", duplicates)


columns = con.execute("""
    DESCRIBE SELECT * FROM read_parquet('data/processed/splits/train.parquet')
""").fetchall()

for column in columns:
    print(column[0], ":", column[1])

con.close()
print("\nValidation completed.")
