# Rain forecasting with Spark and HDFS

A daily sensor file goes into HDFS. Spark cleans the readings and writes Parquet. A small LSTM uses three days of temperature, humidity, pressure and light to forecast rain. This repository preserves the original coursework, including the limitations below.

## Local lab setup

Use Docker Compose on Linux or WSL. The Compose file expects the checkout at `/srv/data/weather`, mounted at `/project` in Spark. Use a dedicated directory and give the Spark process write access to model storage. Use an isolated host. The original Compose file publishes ports on all host interfaces. Stop any other lab using the same ports first.

Supply CSV files in `incoming/weather_YYYY-MM-DD.csv` with headers `ts,temp_c,rh_percent,pressure_hpa,ldr_raw,rain_raw`. Timestamps are Unix seconds. Data and trained models are not included.

```sh
docker compose config --quiet
docker compose up -d namenode datanode spark-master spark-worker
docker compose ps
docker exec weather-namenode hdfs dfs -mkdir -p /weather/raw
bash sync_and_process.sh
docker exec weather-namenode hdfs dfs -ls /weather/clean
```

Run the sync once per day after HDFS and Spark are ready. The host and Spark container each calculate yesterday separately. Check that their dates match and verify the upload in HDFS. Reprocessing appends duplicate observations. Inspect Spark jobs at http://localhost:8088.

## Training and prediction

Run from a Python environment **inside the Compose network** with Java, Spark and the dependencies in `requirements.txt`. The stock Spark image does not install the Python ML packages for you. Match PySpark to the cluster version (3.5.0). The original training script writes its three files to `/srv/data/weather` and prediction reads from the current directory. The Compose mount at `/project` does not automatically create that output path inside Spark. Make sure the output directory is writable and persistent before training.

```sh
cd /project
python3 train_lstm.py
cd /srv/data/weather
python3 /project/predict_today.py
```

## Limits of the original experiment

- The training script shifts the rain label and then indexes one step beyond the window. With complete daily observations, a window covering days 1–3 targets day 5, even though the output says tomorrow.
- Scaling happens before the train/test split. This can make the reported accuracy unreliable.
- The weekly script references older script and model names. Leave it unscheduled.
- Spark collects the cleaned records into pandas, so they must fit in driver memory.
