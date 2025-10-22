"""
Uses the trained LSTM model to predict if it will rain tomorrow
"""

from tensorflow.keras.models import load_model
import joblib
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession

print("🔮 Rain Prediction System\n")

# ============================================
# STEP 1: Load the Trained Model
# ============================================
print("📂 Loading model...")

try:
    model = load_model("lstm_daily.h5")
    scaler = joblib.load("scaler_daily.pkl")
    config = joblib.load("config_daily.pkl")
    print("✅ Model loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: Model not found. Please train the model first using train_lstm_simple.py")
    exit()

# ============================================
# STEP 2: Get Recent Weather Data
# ============================================
print("📡 Fetching recent weather data...")

DAYS_TO_LOOK_BACK = config['days_to_look_back']
features = config['features']

# Load data from Hadoop
spark = SparkSession.builder.appName("SimpleRainPredict").getOrCreate()
df = spark.read.parquet("hdfs://weather-namenode:9000/weather/clean").toPandas()

# Convert to daily averages
df["ts"] = pd.to_datetime(df["ts"], unit='s')  # Convert Unix timestamp to datetime
df["ts"] = df["ts"].dt.tz_localize('UTC').dt.tz_convert('Asia/Bangkok')  # Convert to +7 timezone
df = df.sort_values("ts")
df.set_index("ts", inplace=True)

daily = df.resample("1D").agg({
    "temp_c": "mean",
    "rh_percent": "mean",
    "pressure_hpa": "mean",
    "ldr_raw": "mean",
    "rain_raw": "min"       # Include rain sensor data
})

# Fill any missing values
daily = daily.fillna(method='ffill').fillna(method='bfill')

# Get the most recent N days
recent_data = daily[features].tail(DAYS_TO_LOOK_BACK)

if len(recent_data) < DAYS_TO_LOOK_BACK:
    print(f"⚠️  Warning: Only {len(recent_data)} days available, need {DAYS_TO_LOOK_BACK}")
    print("   Prediction may be less accurate.")

print(f"📅 Using weather data from last {len(recent_data)} days:")
print(f"   From: {recent_data.index[0].date()}")
print(f"   To:   {recent_data.index[-1].date()}\n")

# ============================================
# STEP 3: Prepare Data for Prediction
# ============================================
# Scale the data (same way as training)
X = scaler.transform(recent_data.values)

# Reshape to model's expected format: (1 example, N days, 4 features)
X_sequence = X.reshape(1, DAYS_TO_LOOK_BACK, len(features))

# ============================================
# STEP 4: Make Prediction
# ============================================
print("🤖 Making prediction...\n")

# Get probability of rain (0.0 to 1.0)
rain_probability = model.predict(X_sequence, verbose=0)[0][0]

# ============================================
# STEP 5: Show Results
# ============================================
print("="*50)
print("📊 PREDICTION FOR TOMORROW")
print("="*50)
print(f"Rain Probability: {rain_probability*100:.1f}%\n")

if rain_probability > 0.7:
    print("🌧️  HIGH CHANCE OF RAIN!")
    print("   ☔ Bring in your clothes")
    print("   🌂 Don't forget your umbrella!")
elif rain_probability > 0.5:
    print("🌦️  MODERATE CHANCE OF RAIN")
    print("   ⚠️  Consider bringing clothes inside")
elif rain_probability > 0.3:
    print("⛅ LOW CHANCE OF RAIN")
    print("   👍 Probably safe, but keep an eye on weather")
else:
    print("☀️  CLEAR SKIES EXPECTED!")
    print("   👕 Safe to hang clothes outside")

print("="*50)

spark.stop()
print("\n✅ Prediction complete!")
