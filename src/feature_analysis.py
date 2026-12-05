
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA = Path("data/processed/splits/train.parquet")
OUTPUT = Path("data/processed/analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

features = [
    "previous_price",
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
    "previous_amount"
]

columns = ["target_price"] + features

summary = con.execute(f"""
    SELECT
        {", ".join(f'COUNT("{c}") AS "{c}"' for c in columns)},
        COUNT(*) AS total_rows
    FROM read_parquet('{DATA.as_posix()}')
""").df()

missing = pd.DataFrame({
    "feature": columns,
    "missing_count": [
        int(summary.iloc[0]["total_rows"] - summary.iloc[0][c])
        for c in columns
    ]
})

missing["missing_percent"] = (
    missing["missing_count"] / summary.iloc[0]["total_rows"] * 100
)

missing.to_csv(OUTPUT / "missing_values.csv", index=False)

stats = con.execute(f"""
    SELECT
        {", ".join(
            f'quantile_cont("{c}", 0.01) AS "{c}_p01", '
            f'quantile_cont("{c}", 0.50) AS "{c}_median", '
            f'quantile_cont("{c}", 0.99) AS "{c}_p99"'
            for c in columns
        )}
    FROM read_parquet('{DATA.as_posix()}')
""").df()

stats.to_csv(OUTPUT / "feature_statistics.csv", index=False)

sample = con.execute(f"""
    SELECT {", ".join(columns)}
    FROM read_parquet('{DATA.as_posix()}')
    USING SAMPLE 300000
""").df()

correlation = sample.corr(method="spearman")

correlation.to_csv(OUTPUT / "correlation.csv")

plt.figure(figsize=(15, 12))
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.tight_layout()
plt.savefig(OUTPUT / "correlation_heatmap.png", dpi=300)
plt.close()

print("MISSING VALUES")
print(missing.to_string(index=False))

print("\nFEATURE STATISTICS")
print(stats.T.to_string())

print("\nCORRELATION WITH TARGET")
print(
    correlation["target_price"]
    .drop("target_price")
    .sort_values(key=abs, ascending=False)
)

print("\nAnalysis completed.")
print(f"Results saved in {OUTPUT}")
