"""
Scaling study for the streaming structures: runs the same stream (5% duplicates)
through the Bloom filter, count-min sketch and reservoir sampler at each dataset
size, and records runtime and structure sizes.

Usage: python src/streaming/benchmark.py
"""
import csv
import random
import time
from pathlib import Path

import pyarrow.parquet as pq

from sketches import BloomFilter, CountMinSketch, ReservoirSampler

DATASETS = {
    "1k": "data/processed/subsets/videos_v1_1k.parquet",
    "10k": "data/processed/subsets/videos_v1_10k.parquet",
    "100k": "data/processed/subsets/videos_v1_100k.parquet",
    "full": "data/processed/videos_v1",
}
DUP_RATE, MAX_DELAY, SEED = 0.05, 5000, 42

rows = []
for name, path in DATASETS.items():
    table = pq.read_table(path, columns=["video_id", "tags", "published_at"])
    table = table.sort_by([("published_at", "ascending"), ("video_id", "ascending")])
    ids = table.column("video_id").to_pylist()
    tags = table.column("tags").to_pylist()

    rng = random.Random(SEED)
    arrivals = [(float(i), i) for i in range(len(ids))]
    arrivals += [(i + rng.uniform(1, MAX_DELAY), i) for i in range(len(ids)) if rng.random() < DUP_RATE]
    arrivals.sort()

    bloom = BloomFilter(len(ids), fp_rate=0.01)
    cms = CountMinSketch(epsilon=0.0001)
    reservoir = ReservoirSampler(1000, seed=SEED)

    start = time.perf_counter()
    for _, i in arrivals:
        if not bloom.add(ids[i]):
            for tag in tags[i]:
                cms.add(tag)
            reservoir.add(ids[i])
    seconds = time.perf_counter() - start

    rows.append(
        {
            "dataset": name,
            "videos": len(ids),
            "arrivals": len(arrivals),
            "seconds": round(seconds, 2),
            "arrivals_per_sec": round(len(arrivals) / seconds),
            "bloom_kb": round(bloom.size_kb),
            "cms_kb": round(cms.size_kb)
        }
    )
    print(rows[-1])

Path("results").mkdir(exist_ok=True)
with open("results/scaling_streaming.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Wrote results/scaling_streaming.csv")