from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_unixtime, when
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
              .withColumn("rain_level", 
                  when(col("rain_raw") < 500, 5)  # Storm
                  .when(col("rain_raw") < 1500, 4)  # Heavy rain
                  .when(col("rain_raw") < 2500, 3)  # Rain
                  .when(col("rain_raw") < 3500, 2)  # Light rain
                  .when(col("rain_raw") >= 3500, 1)  # No rain
                  .otherwise(None))
              .withColumn("light_level",
                  when(col("ldr_raw") < 500, 1)  # Dark/Night
                  .when(col("ldr_raw") < 1500, 2)  # Dim
                  .when(col("ldr_raw") < 2500, 3)  # Moderate
                  .when(col("ldr_raw") < 3500, 4)  # Bright
                  .when(col("ldr_raw") >= 3500, 5)  # Very bright
                  .otherwise(None))
              .dropDuplicates()
              .filter(col("temp_c").isNotNull()))

# --- Write to Parquet (append mode) ---
df_clean.write.mode("append").parquet(clean_path)

print(f"✅ Successfully processed {raw_path} → {clean_path}")
spark.stop()