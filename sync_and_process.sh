#!/bin/bash
YESTERDAY=$(date -d "yesterday" '+%Y-%m-%d')
SRC_DIR="/srv/data/weather/incoming"
DST_DIR="/weather/raw"

echo "[INFO] Starting daily weather sync for $YESTERDAY"

# Upload yesterday's CSV to HDFS
if [ -f "$SRC_DIR/weather_${YESTERDAY}.csv" ]; then
  docker exec -i weather-namenode hdfs dfs -put -f "$SRC_DIR/weather_${YESTERDAY}.csv" $DST_DIR/
  echo "[OK] Uploaded weather_${YESTERDAY}.csv to HDFS"
else
  echo "[WARN] File not found: weather_${YESTERDAY}.csv"
  exit 1
fi

# Run Spark processing on cluster
docker exec -i weather-spark-master /opt/spark/bin/spark-submit \
  --master spark://weather-spark-master:7077 \
  /project/process_weather.py

echo "[DONE] Spark job complete for $YESTERDAY"