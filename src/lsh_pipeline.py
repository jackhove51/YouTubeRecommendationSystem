import sys
import math
import random
import zlib
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, struct
from pyspark.sql.types import ArrayType, StringType
import os

# Windows only: Spark needs winutils.exe for some file operations. Respect an existing
# HADOOP_HOME; otherwise fall back to C:/hadoop if it exists.
if os.name == "nt":
    hadoop_home = os.environ.get("HADOOP_HOME") or "C:/hadoop"
    if os.path.exists(os.path.join(hadoop_home, "bin", "winutils.exe")):
        os.environ["HADOOP_HOME"] = hadoop_home
        os.environ["PATH"] += os.pathsep + os.path.join(hadoop_home, "bin")

# --- Configuration ---
DATA_PATH = "data/processed/videos_v1" # Spark will read all 20 year-folders automatically
OUT_PATH = "data/processed/lsh_candidate_pairs.parquet"
K_SHINGLE = 4
NUM_HASHES = 100
BANDS = 20      # b=20, r=5 -> Balanced threshold (~0.55)
ROWS = 5

PRIME = 4294967311 

def get_spark_session():
    return SparkSession.builder \
        .appName("FinalLSHPipeline") \
        .master("local[*]") \
        .config("spark.driver.memory", "8g") \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()

def shingle_text(text, k):
    if not text:
        return []
    return list(set([text[i:i+k] for i in range(len(text) - k + 1)]))

shingle_udf = udf(lambda text: shingle_text(text, K_SHINGLE), ArrayType(StringType()))

def generate_hash_functions(num_hashes):
    random.seed(42)
    hash_funcs = []
    for _ in range(num_hashes):
        a = random.randint(1, PRIME - 1)
        b = random.randint(0, PRIME - 1)
        hash_funcs.append((a, b))
    return hash_funcs

HASH_FUNCS = generate_hash_functions(NUM_HASHES)

def minhash_signature(shingles):
    shingle_hashes = [zlib.crc32(s.encode('utf-8')) % PRIME for s in shingles]
    signature = []
    for a, b in HASH_FUNCS:
        min_hash = float('inf')
        for h in shingle_hashes:
            val = (a * h + b) % PRIME
            if val < min_hash:
                min_hash = val
        signature.append(min_hash)
    return signature

def lsh_banding(video_id, signature, bands, rows):
    candidates = []
    for b in range(bands):
        band_sig = tuple(signature[b * rows : (b + 1) * rows])
        bucket_key = zlib.crc32(str(band_sig).encode('utf-8'))
        candidates.append(((b, bucket_key), video_id))
    return candidates

def main():
    spark = get_spark_session()
    
    print(f"Loading FULL dataset from {DATA_PATH}...")
    # Spark's read.parquet automatically detects the nested folders and reads all parquet files
    df = spark.read.parquet(DATA_PATH).select("video_id", "text_clean").filter(col("text_clean") != "")
    
    print(f"Total videos to process: {df.count():,}")
    
    print("Generating shingles...")
    df_shingled = df.withColumn("shingles", shingle_udf(col("text_clean")))
    df_shingled = df_shingled.repartition(100) # Optimize partition count for full dataset
    
    print("Computing MinHash signatures (This is the heavy lifting)...")
    sig_rdd = df_shingled.rdd.map(lambda row: (row['video_id'], minhash_signature(row['shingles'])))
    
    print(f"Running LSH Banding (b={BANDS}, r={ROWS})...")
    banded_rdd = sig_rdd.flatMap(lambda x: lsh_banding(x[0], x[1], BANDS, ROWS))
    
    print("Generating candidate pairs...")
    candidate_pairs_rdd = banded_rdd.groupByKey() \
        .flatMap(lambda x: [(a, b) for a in x[1] for b in x[1] if a < b]) \
        .distinct()
        
    print("Converting to DataFrame and saving for Sabina...")
    # Create a schema for the output
    candidate_df = candidate_pairs_rdd.map(lambda p: (p[0], p[1])).toDF(["video_id_1", "video_id_2"])
    
    # Write to parquet so Sabina can just load it
    candidate_df.write.mode("overwrite").parquet(OUT_PATH)
    
    print(f"SUCCESS! Saved candidate pairs to {OUT_PATH}")
    spark.stop()

if __name__ == "__main__":
    main()