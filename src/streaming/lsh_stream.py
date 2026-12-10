"""
LSH matching on the stream: replays videos in published_at order. Each arriving
video gets a MinHash signature, is looked up in the band buckets (candidate
neighbors among earlier videos), and is then added to the index.

Uses the same shingling, MinHash and banding functions (and b=20, r=5) as
lsh_pipeline.py, so the candidates match the batch pipeline's.

Usage: python src/streaming/lsh_stream.py or 
python src/streaming/lsh_stream.py data/processed/subsets/videos_v1_10k.parquet
"""

import os
import sys
import time

import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lsh_pipeline import BANDS, ROWS, K_SHINGLE, lsh_banding, minhash_signature, shingle_text

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "data/processed/subsets/videos_v1_10k.parquet"
CHECK_EVERY = 50  # compute exact Jaccard for every 50th arrival

table = pq.read_table(SOURCE, columns=["video_id", "text_clean", "published_at"])
table = table.sort_by([("published_at", "ascending"), ("video_id", "ascending")])
ids = table.column("video_id").to_pylist()
texts = table.column("text_clean").to_pylist()

index = {}  # (band, bucket) -> video ids already seen
shingles = {}  # video id -> shingle set, only to check the candidates
total_candidates = with_candidates = checked = 0
jaccard_sum = 0.0
start = time.perf_counter()

for n, (vid, text) in enumerate(zip(ids, texts)):
    sh = shingle_text(text, K_SHINGLE)
    keys = [key for key, _ in lsh_banding(vid, minhash_signature(sh), BANDS, ROWS)]

    candidates = set()
    for key in keys:
        candidates.update(index.get(key, ()))
        index.setdefault(key, []).append(vid)

    total_candidates += len(candidates)
    with_candidates += bool(candidates)
    shingles[vid] = set(sh)
    if candidates and n % CHECK_EVERY == 0:
        mine = shingles[vid]
        jaccard_sum += sum(len(mine & shingles[c]) / len(mine | shingles[c]) for c in candidates) / len(candidates)
        checked += 1

seconds = time.perf_counter() - start
print(f"{len(ids):,} arrivals in {seconds:.1f}s ({1000 * seconds / len(ids):.1f} ms each)")
print(f"b={BANDS}, r={ROWS}: {total_candidates / len(ids):.2f} candidates per arrival on average")
print(f"{with_candidates:,} arrivals ({with_candidates / len(ids):.1%}) matched at least one earlier video")
if checked:
    print(f"mean exact Jaccard of candidates (sampled {checked} arrivals): {jaccard_sum / checked:.3f}")