"""
Predicts if it will rain tomorrow based on the last 7 days of weather
"""

import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

# ============================================
# Configuration
# ============================================
DAYS_TO_LOOK_BACK = 3  # Use 3 days of history to predict tomorrow (reduced for limited data)
RAIN_THRESHOLD = 2000  # Rain sensor threshold (0-4095, lower = wetter)

# ============================================
# STEP 1: Load Data from Hadoop
# ============================================
print("📁 Loading weather data...")
spark = SparkSession.builder.appName("SimpleRainPredict").getOrCreate()
df = spark.read.parquet("hdfs://weather-namenode:9000/weather/clean").toPandas()

print(f"   Raw data loaded: {len(df)} rows")
print(f"   Columns: {list(df.columns)}")

# Convert to datetime and sort by time
df["ts"] = pd.to_datetime(df["ts"], unit='s')  # Convert Unix timestamp to datetime
df["ts"] = df["ts"].dt.tz_localize('UTC').dt.tz_convert('Asia/Bangkok')  # Convert to +7 timezone
df = df.sort_values("ts")

print(f"   Date range: {df['ts'].min()} to {df['ts'].max()}")

# ============================================
# STEP 2: Convert Hourly Data to Daily Data
# ============================================
print("📅 Converting to daily averages...")
df.set_index("ts", inplace=True)

# Calculate daily averages
daily = df.resample("1D").agg({
    "temp_c": "mean",           # Average temperature per day
    "rh_percent": "mean",       # Average humidity per day
    "pressure_hpa": "mean",     # Average pressure per day
    "ldr_raw": "mean",          # Average light level (lower = cloudier)
    "rain_raw": "min"           # Minimum rain sensor value (lower = wetter)
})

print(f"   After resampling: {len(daily)} days")
print(f"   Missing values per column:")
for col in daily.columns:
    missing = daily[col].isna().sum()
    print(f"      {col}: {missing} missing")

# Only drop rows where ALL values are NaN (completely empty days)
daily = daily.dropna(how='all')
print(f"   After removing empty days: {len(daily)} days")

# Fill any remaining NaN values with forward fill, then backward fill
daily = daily.fillna(method='ffill').fillna(method='bfill')

print(f"✅ Total days of data: {len(daily)}")

# ============================================
# STEP 3: Convert Rain Sensor to Binary
# ============================================
print("🌧️  Converting rain sensor readings...")

# Rain sensor: 0-4095 (analog reading)
# Lower values = wet (raining), Higher values = dry
# Typical threshold: < 2000 means rain detected

# Convert to binary: 1 = rain, 0 = no rain
daily["rain_detected"] = (daily["rain_raw"] < RAIN_THRESHOLD).astype(int)

rain_days = daily["rain_detected"].sum()
total_days = len(daily)
print(f"   Rain threshold: {RAIN_THRESHOLD}")
print(f"   Days with rain: {rain_days} ({rain_days/total_days*100:.1f}%)")
print(f"   Days without rain: {total_days - rain_days} ({(total_days-rain_days)/total_days*100:.1f}%)")

# ============================================
# STEP 4: Prepare Input (X) and Output (y)
# ============================================
print("🎯 Preparing training data...")

# Features we'll use to predict rain
features = ["temp_c", "rh_percent", "pressure_hpa", "ldr_raw"]

# Create tomorrow's rain column (what we want to predict)
daily["rain_tomorrow"] = daily["rain_detected"].shift(-1)

print(f"   Before removing last day: {len(daily)} days")

# Only remove the last day (which has NaN for rain_tomorrow)
daily = daily[:-1]

print(f"   After removing last day: {len(daily)} days")

# Check if we still have data
if len(daily) == 0:
    print("\n❌ ERROR: No data remaining after processing!")
    print("   This usually means you don't have enough data.")
    print("   You need at least 10-14 days of data to train the model.")
    spark.stop()
    exit(1)

# X = weather features (temperature, humidity, pressure, light)
# y = will it rain tomorrow? (0 or 1)
X = daily[features].values
y = daily["rain_tomorrow"].values

print(f"   Target variable (rain_tomorrow) created")
print(f"   Training examples: {len(X)}")

# ============================================
# STEP 5: Scale Data (make values 0 to 1)
# ============================================
print("⚖️  Scaling data to 0-1 range...")

# Check for minimum data requirement
if len(X) < DAYS_TO_LOOK_BACK + 1:
    print(f"\n❌ ERROR: Not enough data to create sequences!")
    print(f"   You have: {len(X)} days")
    print(f"   You need: At least {DAYS_TO_LOOK_BACK + 1} days")
    print(f"   Recommendation: Collect more data or reduce DAYS_TO_LOOK_BACK")
    spark.stop()
    exit(1)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ============================================
# STEP 6: Create 7-Day Sequences
# ============================================
print("📦 Creating 7-day sequences...")

X_sequences = []
y_labels = []

# Create sliding windows of 7 days
for i in range(len(X_scaled) - DAYS_TO_LOOK_BACK):
    # Take 7 days of weather data
    sequence = X_scaled[i:i+DAYS_TO_LOOK_BACK]
    X_sequences.append(sequence)
    
    # The label is: did it rain on day 8?
    label = y[i+DAYS_TO_LOOK_BACK]
    y_labels.append(label)

# Convert to numpy arrays
X_sequences = np.array(X_sequences)
y_labels = np.array(y_labels)

print(f"📊 Created {len(X_sequences)} training examples")
print(f"   Each example has 7 days × 4 features = shape {X_sequences.shape}")

# ============================================
# STEP 7: Split into Training and Testing Sets
# ============================================
print("✂️  Splitting data: 80% train, 20% test...")

# Check if we have enough sequences
if len(X_sequences) < 10:
    print(f"\n⚠️  WARNING: Very limited data!")
    print(f"   You have: {len(X_sequences)} training sequences")
    print(f"   This is barely enough to train.")
    print(f"\n   Current data breakdown:")
    print(f"   - Total days: {len(daily)} days")
    print(f"   - Needed for 1 sequence: {DAYS_TO_LOOK_BACK} days")
    print(f"   - Training sequences created: {len(X_sequences)}")
    print(f"\n   💡 Recommendations:")
    print(f"   1. Collect at least 30 days of data for decent results")
    print(f"   2. Or reduce DAYS_TO_LOOK_BACK to 3 (need minimum 4 days)")
    
    if len(X_sequences) < 5:
        print(f"\n❌ ERROR: Cannot train with only {len(X_sequences)} sequences!")
        print(f"   Minimum required: 5 sequences (12 days of data)")
        spark.stop()
        exit(1)

# Use first 80% for training, last 20% for testing
split_point = int(len(X_sequences) * 0.8)

# Ensure at least 1 test sample
if split_point >= len(X_sequences):
    split_point = len(X_sequences) - 1

X_train = X_sequences[:split_point]
y_train = y_labels[:split_point]

X_test = X_sequences[split_point:]
y_test = y_labels[split_point:]

print(f"   Training set: {len(X_train)} examples")
print(f"   Testing set: {len(X_test)} examples")

# ============================================
# STEP 8: Build the LSTM Model
# ============================================
print("\n🧠 Building LSTM model...")

model = Sequential([
    # LSTM layer with 32 memory cells
    LSTM(32, input_shape=(DAYS_TO_LOOK_BACK, 4)),  # 3 days × 4 features
    
    # Output layer: predicts probability (0 to 1)
    Dense(1, activation="sigmoid")
])

# Configure how the model learns
model.compile(
    optimizer="adam",                # Learning algorithm
    loss="binary_crossentropy",      # For yes/no predictions
    metrics=["accuracy"]             # Show accuracy while training
)

print("\n📋 Model Summary:")
model.summary()

# ============================================
# STEP 9: Train the Model
# ============================================
print("\n🚀 Training model (this may take a few minutes)...\n")

# Adjust validation split based on data size
if len(X_train) < 5:
    # Not enough data for validation split
    validation_split = 0
    print("⚠️  Too few samples for validation - training without validation")
elif len(X_train) < 10:
    # Use smaller validation split for limited data
    validation_split = 0.1
    print(f"📊 Using 10% validation split (limited data)")
else:
    # Normal validation split
    validation_split = 0.2
    print(f"📊 Using 20% validation split")

history = model.fit(
    X_train, y_train,
    epochs=30,              # Go through data 30 times
    batch_size=min(16, len(X_train)),  # Adjust batch size for small datasets
    validation_split=validation_split,  # Dynamic validation split
    verbose=1               # Show progress
)

# ============================================
# STEP 10: Test the Model
# ============================================
print("\n📊 Testing model on unseen data...")

# Make predictions on test set
predictions = model.predict(X_test)

# Convert probabilities to yes/no (0 or 1)
predictions_binary = (predictions > 0.5).astype(int).flatten()

# Calculate accuracy
correct = (predictions_binary == y_test).sum()
total = len(y_test)
accuracy = correct / total

print(f"\n✅ Test Accuracy: {accuracy*100:.1f}%")
print(f"   Got {correct} out of {total} predictions correct!")

# Warning about accuracy with limited data
if len(X_sequences) < 30:
    print(f"\n⚠️  NOTE: Accuracy may be unreliable with only {len(X_sequences)} sequences.")
    print(f"   Collect more data (30+ days recommended) for better results.")

# Show some example predictions
print("\n🔍 Sample Predictions:")
for i in range(min(5, len(X_test))):
    actual = "RAIN ☔" if y_test[i] == 1 else "NO RAIN ☀️"
    predicted = "RAIN ☔" if predictions_binary[i] == 1 else "NO RAIN ☀️"
    confidence = predictions[i][0] * 100
    match = "✅" if y_test[i] == predictions_binary[i] else "❌"
    print(f"   {match} Actual: {actual:12} | Predicted: {predicted:12} (confidence: {confidence:.1f}%)")

# ============================================
# STEP 11: Save the Model
# ============================================
print("\n💾 Saving model...")

model.save("/srv/data/weather/lstm_daily.h5")
joblib.dump(scaler, "/srv/data/weather/scaler_daily.pkl")
joblib.dump({
    'days_to_look_back': DAYS_TO_LOOK_BACK,
    'features': features,
    'rain_threshold': RAIN_THRESHOLD
}, "/srv/data/weather/config_daily.pkl")

print("✅ Model saved successfully!")
print("📁 Files saved to /srv/data/weather/")

spark.stop()
print("\n🎉 Done! Your model is ready to predict rain!")
