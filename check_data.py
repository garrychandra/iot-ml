"""
Data Diagnostic Script
Run this BEFORE training to check if you have enough data
"""

import pandas as pd
from pyspark.sql import SparkSession

print("🔍 Weather Data Diagnostic")
print("="*50)

# Load data
spark = SparkSession.builder.appName("DataDiagnostic").getOrCreate()
df = spark.read.parquet("hdfs://weather-namenode:9000/weather/clean").toPandas()

print(f"\n📊 RAW DATA:")
print(f"   Total rows: {len(df)}")
print(f"   Columns: {list(df.columns)}")

# Check for missing values
print(f"\n❓ Missing Values:")
for col in df.columns:
    missing = df[col].isna().sum()
    percent = (missing / len(df)) * 100
    print(f"   {col}: {missing} ({percent:.1f}%)")

# Convert timestamp
df["ts"] = pd.to_datetime(df["ts"], unit='s')
df = df.sort_values("ts")
df.set_index("ts", inplace=True)

print(f"\n📅 DATE RANGE:")
print(f"   First record: {df.index[0]}")
print(f"   Last record: {df.index[-1]}")
print(f"   Duration: {(df.index[-1] - df.index[0]).days} days")

# Aggregate to daily
daily = df.resample("1D").agg({
    "temp_c": "mean",
    "rh_percent": "mean",
    "pressure_hpa": "mean",
    "ldr_raw": "mean",
    "rain_raw": "min"
})

print(f"\n📈 DAILY AGGREGATION:")
print(f"   Days created: {len(daily)}")
print(f"   Days with all data: {daily.dropna().shape[0]}")
print(f"   Days with some missing: {daily.isna().any(axis=1).sum()}")

# Check rain sensor
print(f"\n🌧️  RAIN SENSOR ANALYSIS:")
print(f"   Min value: {daily['rain_raw'].min():.0f}")
print(f"   Max value: {daily['rain_raw'].max():.0f}")
print(f"   Mean value: {daily['rain_raw'].mean():.0f}")
print(f"   Median value: {daily['rain_raw'].median():.0f}")

# Test different thresholds
for threshold in [1500, 2000, 2500, 3000]:
    rain_days = (daily['rain_raw'] < threshold).sum()
    percent = (rain_days / len(daily)) * 100
    print(f"   Threshold {threshold}: {rain_days} rain days ({percent:.1f}%)")

# Fill missing values
daily_filled = daily.fillna(method='ffill').fillna(method='bfill')

print(f"\n✅ FINAL CHECK:")
print(f"   Days available for training: {len(daily_filled) - 1}")
print(f"   Minimum needed for LSTM (7-day): 8 days")
print(f"   Recommended minimum: 30 days")

if len(daily_filled) - 1 < 8:
    print("\n❌ NOT ENOUGH DATA!")
    print("   You need at least 8 days of data.")
    print(f"   You currently have: {len(daily_filled) - 1} days")
elif len(daily_filled) - 1 < 30:
    print("\n⚠️  WARNING: Limited data")
    print("   You have enough to train, but accuracy will be low.")
    print(f"   Current: {len(daily_filled) - 1} days")
    print("   Recommended: At least 30 days")
else:
    print("\n✅ You have enough data to train!")
    print(f"   Total usable days: {len(daily_filled) - 1}")

spark.stop()
print("\n" + "="*50)
