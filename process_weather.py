from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_unixtime
from datetime import date, timedelta

# --- Determine yesterday's date ---
yesterday = (date.today() - timedelta(days=1)).isoformat()
raw_path = f"hdfs://weather-namenode:9000/weather/raw/weather_{yesterday}.csv"
clean_path = "hdfs://weather-namenode:9000/weather/clean/"

# --- Spark Session ---
spark = SparkSession.builder \
    .appName(f"WeatherClean_{yesterday}") \
    .master("spark://weather-spark-master:7077") \
    .getOrCreate()

# --- Load, clean, transform ---
df = spark.read.csv(raw_path, header=True, inferSchema=True)
df_clean = (df.withColumn("datetime", from_unixtime(col("ts")))
              .dropDuplicates()
              .filter(col("temp_c").isNotNull()))

# --- Write to Parquet (append mode) ---
df_clean.write.mode("append").parquet(clean_path)

print(f"✅ Successfully processed {raw_path} → {clean_path}")
spark.stop()