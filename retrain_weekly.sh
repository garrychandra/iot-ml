#!/bin/bash

# Weekly LSTM Retraining Script
# This script retrains the model with updated data every week
# Run this with cron on Sunday nights

echo "========================================"
echo "🔄 Weekly LSTM Model Retraining"
echo "Started: $(date)"
echo "========================================"

# Navigate to project directory
cd /home/user/iot-ml || exit 1

# Activate Python environment if you have one
# Uncomment if using virtual environment:
# source venv/bin/activate

# Step 1: Backup old model
echo ""
echo "📦 Backing up current model..."
BACKUP_DIR="/srv/data/weather/backups"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p "$BACKUP_DIR"

if [ -f "/srv/data/weather/lstm_simple.h5" ]; then
    cp /srv/data/weather/lstm_simple.h5 "$BACKUP_DIR/lstm_simple_$TIMESTAMP.h5"
    cp /srv/data/weather/scaler_simple.pkl "$BACKUP_DIR/scaler_simple_$TIMESTAMP.pkl"
    cp /srv/data/weather/config_simple.pkl "$BACKUP_DIR/config_simple_$TIMESTAMP.pkl"
    echo "✅ Backup created: lstm_simple_$TIMESTAMP.h5"
else
    echo "ℹ️  No existing model to backup (first run)"
fi

# Step 2: Run training script
echo ""
echo "🧠 Starting model training..."
python3 train_lstm_simple.py

# Check if training was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Training completed successfully!"
    
    # Step 3: Validate new model
    echo ""
    echo "🔍 Validating new model..."
    python3 predict_simple.py > /tmp/validation_output.txt
    
    if [ $? -eq 0 ]; then
        echo "✅ Model validation passed!"
        
        # Optional: Clean up old backups (keep only last 4 weeks)
        echo ""
        echo "🗑️  Cleaning up old backups (keeping last 4 weeks)..."
        find "$BACKUP_DIR" -name "lstm_simple_*.h5" -type f -mtime +28 -delete
        find "$BACKUP_DIR" -name "scaler_simple_*.pkl" -type f -mtime +28 -delete
        find "$BACKUP_DIR" -name "config_simple_*.pkl" -type f -mtime +28 -delete
        echo "✅ Cleanup complete"
        
    else
        echo "❌ Model validation failed!"
        echo "⚠️  Restoring previous model..."
        cp "$BACKUP_DIR/lstm_simple_$TIMESTAMP.h5" /srv/data/weather/lstm_simple.h5
        cp "$BACKUP_DIR/scaler_simple_$TIMESTAMP.pkl" /srv/data/weather/scaler_simple.pkl
        cp "$BACKUP_DIR/config_simple_$TIMESTAMP.pkl" /srv/data/weather/config_simple.pkl
        echo "✅ Previous model restored"
        exit 1
    fi
else
    echo "❌ Training failed!"
    echo "⚠️  Previous model remains in use"
    exit 1
fi

# Step 4: Log completion
echo ""
echo "========================================"
echo "✅ Retraining completed successfully"
echo "Finished: $(date)"
echo "========================================"

# Optional: Send notification (uncomment if you have mail configured)
# echo "LSTM model retrained successfully on $(date)" | mail -s "ML Model Update" your-email@example.com

exit 0
