import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import os
import re
import json
import traceback
from pathlib import Path

os.environ["HADOOP_HOME"] = "C:/hadoop"
os.environ["PATH"] += os.pathsep + os.environ["HADOOP_HOME"] + "/bin"

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.functions import col, udf, desc, lit
from pyspark.sql.types import ArrayType, StringType, FloatType
from pyspark.sql.window import Window
from pyspark import StorageLevel

# --- Configuration ---
CORPUS_PATH     = "data/processed/videos_v1"
OUT_DIR         = os.path.abspath("data/processed")
RECS_DIR        = os.path.join(OUT_DIR, "recommendations")
PARQUET_DIR     = os.path.join(RECS_DIR, "parquet")
CATEGORIES_JSON = "data/reference/categories.json"

K_SHINGLE       = 4
TOP_K           = 5
JACCARD_MIN     = 0.01
NUM_WORKERS     = 4


def get_spark_session():
    return SparkSession.builder \
        .appName("CategoryTargetedJaccard") \
        .master(f"local[{NUM_WORKERS}]") \
        .config("spark.driver.memory", "5g") \
        .config("spark.driver.maxResultSize", "1g") \
        .config("spark.sql.shuffle.partitions", "20") \
        .config("spark.python.worker.reuse", "true") \
        .config("spark.python.worker.faulthandler.enabled", "true") \
        .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "500") \
        .config("spark.memory.fraction", "0.6") \
        .config("spark.memory.storageFraction", "0.4") \
        .config("spark.hadoop.hadoop.native.lib", "false") \
        .config("spark.hadoop.io.native.lib.available", "false") \
        .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2") \
        .config("spark.sql.sources.commitProtocolClass",
                "org.apache.spark.sql.execution.datasources.SQLHadoopMapReduceCommitProtocol") \
        .config("spark.hadoop.fs.file.impl.disable.cache", "true") \
        .getOrCreate()


def shingle_text(text, k):
    if not text:
        return []
    return list(set([text[i:i + k] for i in range(len(text) - k + 1)]))


shingle_udf = udf(lambda t: shingle_text(t, K_SHINGLE), ArrayType(StringType()))


def safe_filename(s, maxlen=80):
    s = re.sub(r'[^\w\s-]', '', s or '').strip().replace(' ', '_')
    return s[:maxlen] if s else "untitled"


def load_category_names():
    path = Path(CATEGORIES_JSON)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {item["id"]: item["snippet"]["title"] for item in data.get("items", [])}
    except Exception:
        return {}


def process_target(spark, corpus_shingled, target, category_name, category_id):
    tid = target["video_id"]
    title = (target["title"] or "untitled").replace("\n", " ").strip()
    t_shing = target["shingles"] or []

    cat_label = f"{category_name} [{category_id}]"
    # Truncate ONLY for the console log so the table doesn't break
    console_title = title[:42] + "..." if len(title) > 42 else title
    print(f"  [{cat_label:<35}] {console_title:<45}", end=" ", flush=True)

    if not t_shing:
        print("→ SKIP (no shingles)")
        return

    target_bc = spark.sparkContext.broadcast(frozenset(t_shing))
    target_len = len(target_bc.value)

    def sim(other):
        try:
            if not other:
                return 0.0
            s = set(other)
            if not s:
                return 0.0
            inter = len(target_bc.value & s)
            union_size = target_len + len(s) - inter
            return float(inter) / union_size if union_size > 0 else 0.0
        except Exception:
            return 0.0

    sim_udf = udf(sim, FloatType())

    # GLOBAL SEARCH: No category filter applied here.
    top_k = corpus_shingled \
        .filter(col("video_id") != tid) \
        .withColumn("exact_jaccard", sim_udf(col("shingles"))) \
        .filter(col("exact_jaccard") > JACCARD_MIN) \
        .orderBy(desc("exact_jaccard")) \
        .limit(TOP_K) \
        .select("video_id", "title", "channel_id", "exact_jaccard") \
        .collect()

    cat_slug = safe_filename(category_name or f"cat_{category_id}")
    file_base = f"cat_{category_id}_{cat_slug}__{safe_filename(title)}"
    
    # --- 1. Save Parquet File ---
    if top_k:
        rec_data = [(r["video_id"], r["title"], r["channel_id"], r["exact_jaccard"]) for r in top_k]
        rec_df = spark.createDataFrame(rec_data, ["video_id", "title", "channel_id", "exact_jaccard"])
        rec_df.write.mode("overwrite").parquet(os.path.join(PARQUET_DIR, file_base + ".parquet"))

    # --- 2. Save TXT File ---
    txt_path = os.path.join(RECS_DIR, file_base + ".txt")
    
    lines = [
        f"{title} ({tid})",
        f"https://www.youtube.com/watch?v={tid}",   # <-- Added Target Link
        "",
        f"Exact Jaccard Similarity ({category_name})"
    ]
    for i, r in enumerate(top_k, 1):
        # FULL TITLE (No truncation in the txt file)
        rec_title = (r["title"] or "untitled").replace("\n", " ").strip()
        lines.append(f"  {i}. {rec_title} (Similarity: {r['exact_jaccard']:.4f})")
        lines.append(f"     https://www.youtube.com/watch?v={r['video_id']}")
        lines.append(f"     Channel ID: {r['channel_id']}")

    Path(txt_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {len(top_k)} recs → {os.path.basename(txt_path)}")

    try:
        target_bc.unpersist()
    except Exception:
        pass


def main():
    os.makedirs(RECS_DIR, exist_ok=True)
    os.makedirs(PARQUET_DIR, exist_ok=True)

    spark = get_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Loading {CORPUS_PATH}...")
    corpus = spark.read.parquet(CORPUS_PATH) \
        .select("video_id", "title", "channel_id", "view_count", "category_id", "text_clean") \
        .filter(col("text_clean") != "") \
        .filter(col("view_count").isNotNull())
    print(f"Corpus size: {corpus.count():,}")

    print("Shingling full corpus (persist MEMORY_AND_DISK)...")
    corpus_shingled = corpus \
        .withColumn("shingles", shingle_udf(col("text_clean"))) \
        .select("video_id", "title", "channel_id", "view_count", "category_id", "shingles") \
        .persist(StorageLevel.MEMORY_AND_DISK)
    print(f"Cached: {corpus_shingled.count():,} rows")

    cat_names = load_category_names()

    w = Window.partitionBy("category_id").orderBy(desc("view_count"))
    top_per_cat = corpus_shingled \
        .withColumn("rank", F.row_number().over(w)) \
        .filter(col("rank") == 1) \
        .select("category_id", "video_id", "title", "view_count", "shingles")

    top_vids = top_per_cat.collect()

    print(f"\n{'=' * 60}")
    print(f"Top video per category ({len(top_vids)} categories found)")
    print(f"{'=' * 60}")
    for r in top_vids:
        cid = r["category_id"]
        cname = cat_names.get(cid, f"cat_{cid}")
        safe_title = (r["title"] or "")[:45].replace("\n", " ")
        print(f"  [{cname:<30}] {safe_title:<45} | {r['view_count']:>15,}")

    print(f"\n{'=' * 60}")
    print("Processing each category target (GLOBAL search, top 5 similar)")
    print(f"{'=' * 60}")
    for r in top_vids:
        cid = r["category_id"]
        cname = cat_names.get(cid, f"cat_{cid}")
        try:
            process_target(spark, corpus_shingled, r, cname, cid)
        except Exception as e:
            print(f"→ CRASHED: {type(e).__name__}: {str(e)[:150]}")
            traceback.print_exc()

    print(f"\n✅ DONE.")
    print(f"Txt files     : {RECS_DIR}")
    print(f"Parquet files : {PARQUET_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()