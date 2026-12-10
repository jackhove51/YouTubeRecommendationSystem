import sys
import os

# Windows Hadoop fix — MUST be set before SparkSession is created
os.environ["HADOOP_HOME"] = "C:/hadoop"
os.environ["PATH"] += os.pathsep + os.environ["HADOOP_HOME"] + "/bin"

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf
from pyspark.sql.types import ArrayType, StringType, FloatType

# --- Configuration ---
DATA_PATH = "data/processed/subsets/videos_v1_cat23.parquet"
OUT_PATH  = "data/processed/exact_ground_truth.parquet"
K_SHINGLE = 4
LIMIT_VIDEOS = 1000 
def get_spark_session():
    return SparkSession.builder \
        .appName("ExactJaccardGroundTruth") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.driver.maxResultSize", "1g") \
        .config("spark.sql.shuffle.partitions", "50") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "true") \
        .config("spark.memory.fraction", "0.6") \
        .config("spark.memory.storageFraction", "0.3") \
        .config("spark.hadoop.hadoop.native.lib", "false") \
        .config("spark.hadoop.io.native.lib.available", "false") \
        .getOrCreate()

def shingle_text(text, k):
    if not text:
        return []
    return list(set([text[i:i+k] for i in range(len(text) - k + 1)]))

shingle_udf = udf(lambda t: shingle_text(t, K_SHINGLE), ArrayType(StringType()))

def exact_jaccard(shingles_a, shingles_b):
    set_a, set_b = set(shingles_a), set(shingles_b)
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return float(intersection) / union if union > 0 else 0.0

jaccard_udf = udf(exact_jaccard, FloatType())

def main():
    spark = get_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Loading SUBSET from {DATA_PATH}...")
    df = spark.read.parquet(DATA_PATH).select("video_id", "text_clean").filter(col("text_clean") != "")
    df = df.limit(LIMIT_VIDEOS)
    count = df.count()

    print(f"Loaded {count:,} videos. This will generate {count*(count-1)/2:,.0f} pairs.")
    print("Expected runtime: 5-15 minutes (much smaller than before).")

    print("Generating shingles...")
    df_shingled = df.withColumn("shingles", shingle_udf(col("text_clean")))

    print("Creating all pairs (Cross Join)...")
    pairs_df = df_shingled.alias("a").crossJoin(df_shingled.alias("b")) \
        .filter("a.video_id < b.video_id") \
        .select(
            col("a.video_id").alias("video_id_1"),
            col("b.video_id").alias("video_id_2"),
            col("a.shingles").alias("shingles1"),
            col("b.shingles").alias("shingles2")
        )

    print("Calculating exact Jaccard...")
    exact_df = pairs_df.withColumn("exact_jaccard", jaccard_udf(col("shingles1"), col("shingles2")))
    filtered_df = exact_df.filter(col("exact_jaccard") > 0.01) \
        .select("video_id_1", "video_id_2", "exact_jaccard")

    print(f"Saving results to {OUT_PATH}...")
    filtered_df.write.mode("overwrite").parquet(OUT_PATH)

    print("Done! exact_ground_truth.parquet is ready.")
    spark.stop()

if __name__ == "__main__":
    main()