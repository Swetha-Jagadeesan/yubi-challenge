
import os
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

INPUT = "data/processed/engineered/train_features.parquet"
OUTPUT = "data/processed/analysis_engineered"

os.makedirs(OUTPUT, exist_ok=True)
os.makedirs("data/temp", exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")
con.execute("SET temp_directory = 'data/temp'")

total_rows = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{INPUT}')"
).fetchone()[0]

print("Total rows:", total_rows)

columns = con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{INPUT}')"
).df()["column_name"].tolist()

exclude = {
    "cusip_id",
    "trade_date",
    "target_price",
    "target_change"
}

features = [c for c in columns if c not in exclude]

print("Number of features:", len(features))

print("\nCalculating missing values...")

missing_expressions = [
    f'COUNT(*) FILTER (WHERE "{c}" IS NULL) AS "{c}"'
    for c in features
]

missing_query = f"""
SELECT {", ".join(missing_expressions)}
FROM read_parquet('{INPUT}')
"""

missing = con.execute(missing_query).df().T
missing.columns = ["missing_count"]
missing["missing_percentage"] = (
    missing["missing_count"] / total_rows * 100
)

missing.to_csv(
    f"{OUTPUT}/missing_values.csv"
)

print(missing.sort_values(
    "missing_percentage",
    ascending=False
))

print("\nTaking a 100,000-row random sample...")

sample_columns = features + ["target_change"]

sample_query = f"""
SELECT {", ".join(f'"{c}"' for c in sample_columns)}
FROM read_parquet('{INPUT}')
USING SAMPLE reservoir(100000 ROWS)
"""

sample = con.execute(sample_query).df()

print("Sample rows:", len(sample))

sample = sample.replace([np.inf, -np.inf], np.nan)

print("\nCalculating sample statistics...")

stats = sample[features].describe(
    percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
).T

stats.to_csv(
    f"{OUTPUT}/feature_statistics.csv"
)

print(stats)

print("\nCalculating Spearman correlations...")

correlations = sample[features + ["target_change"]].corr(
    method="spearman",
    numeric_only=True
)["target_change"].drop("target_change")

correlations = correlations.sort_values(
    key=abs,
    ascending=False
)

correlations.to_csv(
    f"{OUTPUT}/feature_correlations.csv"
)

print(correlations)

print("\nGenerating correlation heatmap...")

top_features = correlations.head(20).index.tolist()

heatmap_data = sample[
    top_features + ["target_change"]
].corr(method="spearman")

plt.figure(figsize=(15, 12))

sns.heatmap(
    heatmap_data,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f"
)

plt.title("Top 20 Feature Correlations with Target Change")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT}/correlation_heatmap.png",
    dpi=300
)

plt.close()

print("\nAnalysis completed.")
print("Results saved in:", OUTPUT)

con.close()
