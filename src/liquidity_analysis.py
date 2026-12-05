
import os
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

INPUT = "data/processed/engineered/train_features.parquet"
OUTPUT = "data/processed/liquidity_analysis"

os.makedirs(OUTPUT, exist_ok=True)
os.makedirs("data/temp", exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")
con.execute("SET temp_directory = 'data/temp'")

print("Starting liquidity analysis...")

total_rows = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{INPUT}')"
).fetchone()[0]

print("Total rows:", total_rows)

# 1. Full-dataset data quality checks

print("\nRunning full-dataset data quality checks...")

quality_query = f"""
SELECT
    COUNT(*) AS total_rows,

    COUNT(*) FILTER (
        WHERE previous_bid IS NULL
    ) AS missing_bid,

    COUNT(*) FILTER (
        WHERE previous_ask IS NULL
    ) AS missing_ask,

    COUNT(*) FILTER (
        WHERE previous_bid IS NULL
          AND previous_ask IS NULL
    ) AS both_quotes_missing,

    COUNT(*) FILTER (
        WHERE previous_bid IS NOT NULL
          AND previous_ask IS NOT NULL
    ) AS both_quotes_available,

    COUNT(*) FILTER (
        WHERE bid_ask_spread < 0
    ) AS negative_spreads,

    COUNT(*) FILTER (
        WHERE bid_ask_spread = 0
    ) AS zero_spreads,

    COUNT(*) FILTER (
        WHERE bid_ask_spread > 0
    ) AS positive_spreads,

    COUNT(*) FILTER (
        WHERE previous_trade_count <= 0
    ) AS nonpositive_trade_counts,

    COUNT(*) FILTER (
        WHERE previous_dvolume <= 0
    ) AS nonpositive_dollar_volume,

    COUNT(*) FILTER (
        WHERE previous_qvolume <= 0
    ) AS nonpositive_quantity_volume

FROM read_parquet('{INPUT}')
"""

quality = con.execute(quality_query).df()

quality.to_csv(
    f"{OUTPUT}/data_quality.csv",
    index=False
)

print(quality.T)

# 2. Random sample for detailed analysis

print("\nTaking a random sample of 150,000 rows...")

sample_query = f"""
SELECT
    previous_price,
    previous_trade_count,
    previous_dvolume,
    previous_qvolume,
    previous_bid,
    previous_ask,
    bid_ask_spread,
    relative_spread,
    mid_price,
    price_mid_deviation,
    missing_bid,
    missing_ask,
    trade_count_avg_5,
    trade_count_avg_20,
    trade_count_sum_20,
    dollar_volume_avg_5,
    dollar_volume_avg_20,
    dollar_volume_sum_20,
    quantity_volume_avg_20,
    price_volatility_5,
    price_volatility_20
FROM read_parquet('{INPUT}')
USING SAMPLE reservoir(150000 ROWS)
"""

df = con.execute(sample_query).df()

df = df.replace([np.inf, -np.inf], np.nan)

print("Sample size:", len(df))

# 3. Quote availability analysis

print("\nAnalysing quote availability...")

quote_summary = pd.DataFrame({
    "metric": [
        "Bid available",
        "Ask available",
        "Both available",
        "Both missing",
        "Crossed quotes",
        "Zero spreads",
        "Positive spreads"
    ],
    "count": [
        df["previous_bid"].notna().sum(),
        df["previous_ask"].notna().sum(),
        (
            df["previous_bid"].notna()
            & df["previous_ask"].notna()
        ).sum(),
        (
            df["previous_bid"].isna()
            & df["previous_ask"].isna()
        ).sum(),
        (
            df["previous_bid"].notna()
            & df["previous_ask"].notna()
            & (df["previous_bid"] > df["previous_ask"])
        ).sum(),
        (df["bid_ask_spread"] == 0).sum(),
        (df["bid_ask_spread"] > 0).sum()
    ]
})

quote_summary["percentage"] = (
    quote_summary["count"] / len(df) * 100
)

quote_summary.to_csv(
    f"{OUTPUT}/quote_availability.csv",
    index=False
)

print(quote_summary)

# 4. Bid-ask spread distribution

valid_spreads = df.loc[
    df["bid_ask_spread"].notna(),
    "bid_ask_spread"
]

spread_stats = valid_spreads.describe(
    percentiles=[0.01, 0.25, 0.50, 0.75, 0.95, 0.99]
)

spread_stats.to_csv(
    f"{OUTPUT}/spread_statistics.csv"
)

print("\nBid-ask spread statistics:")
print(spread_stats)

# 5. Create liquidity activity groups

print("\nCreating liquidity activity groups...")

df["trade_rank"] = df["previous_trade_count"].rank(pct=True)
df["volume_rank"] = df["previous_dvolume"].rank(pct=True)

df["liquidity_score"] = (
    df["trade_rank"] + df["volume_rank"]
) / 2

df["liquidity_group"] = pd.qcut(
    df["liquidity_score"],
    q=3,
    labels=["Low", "Medium", "High"],
    duplicates="drop"
)

print(df["liquidity_group"].value_counts())

# 6. Compare liquidity groups

print("\nComparing liquidity groups...")

group_summary = df.groupby(
    "liquidity_group",
    observed=True
).agg(
    observations=("previous_price", "size"),

    avg_trade_count=("previous_trade_count", "mean"),
    median_trade_count=("previous_trade_count", "median"),

    avg_dollar_volume=("previous_dvolume", "mean"),
    median_dollar_volume=("previous_dvolume", "median"),

    avg_quantity_volume=("previous_qvolume", "mean"),

    avg_bid_ask_spread=("bid_ask_spread", "mean"),
    median_bid_ask_spread=("bid_ask_spread", "median"),

    median_relative_spread=("relative_spread", "median"),

    quote_availability=("bid_ask_spread", lambda x: x.notna().mean() * 100),

    avg_price_volatility_5=("price_volatility_5", "mean"),
    median_price_volatility_5=("price_volatility_5", "median"),

    avg_price_volatility_20=("price_volatility_20", "mean"),
    median_price_volatility_20=("price_volatility_20", "median")
).reset_index()

group_summary.to_csv(
    f"{OUTPUT}/liquidity_group_comparison.csv",
    index=False
)

print(group_summary.to_string(index=False))

# 7. Correlation between liquidity and historical volatility

print("\nLiquidity and volatility correlations...")

liquidity_features = [
    "previous_trade_count",
    "previous_dvolume",
    "previous_qvolume",
    "trade_count_avg_5",
    "trade_count_avg_20",
    "dollar_volume_avg_5",
    "dollar_volume_avg_20",
    "bid_ask_spread",
    "relative_spread"
]

volatility_features = [
    "price_volatility_5",
    "price_volatility_20"
]

correlation_data = df[
    liquidity_features + volatility_features
].corr(method="spearman")

volatility_correlations = correlation_data[
    volatility_features
].loc[liquidity_features]

volatility_correlations.to_csv(
    f"{OUTPUT}/liquidity_volatility_correlations.csv"
)

print(volatility_correlations)

# 8. Visualisations

print("\nGenerating charts...")

plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="liquidity_group",
    order=["Low", "Medium", "High"]
)
plt.title("Observations Across Liquidity Groups")
plt.xlabel("Liquidity Activity Group")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/liquidity_group_counts.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="liquidity_group",
    y="previous_trade_count",
    order=["Low", "Medium", "High"]
)
plt.yscale("log")
plt.title("Trading Activity Across Liquidity Groups")
plt.xlabel("Liquidity Activity Group")
plt.ylabel("Previous Trade Count (log scale)")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/trade_count_by_group.png", dpi=300)
plt.close()

spread_plot = df[
    df["bid_ask_spread"].notna()
    & (df["bid_ask_spread"] >= 0)
].copy()

upper_limit = spread_plot["bid_ask_spread"].quantile(0.99)

spread_plot = spread_plot[
    spread_plot["bid_ask_spread"] <= upper_limit
]

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=spread_plot,
    x="liquidity_group",
    y="bid_ask_spread",
    order=["Low", "Medium", "High"]
)
plt.title("Bid-Ask Spread Across Liquidity Groups")
plt.xlabel("Liquidity Activity Group")
plt.ylabel("Bid-Ask Spread")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/spread_by_group.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="liquidity_group",
    y="price_volatility_20",
    order=["Low", "Medium", "High"]
)
plt.title("Historical Price Volatility Across Liquidity Groups")
plt.xlabel("Liquidity Activity Group")
plt.ylabel("20-Observation Price Volatility")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/volatility_by_group.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation_data,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f"
)
plt.title("Liquidity and Historical Volatility Correlations")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/liquidity_volatility_heatmap.png", dpi=300)
plt.close()

print("\nLiquidity analysis completed.")
print("Results saved in:", OUTPUT)

con.close()
