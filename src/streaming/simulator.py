"""
Stream simulator: replays videos_v1 in published_at order with 5% duplicate
re-arrivals, and runs the three streaming structures over it:
  - Bloom filter: drops video IDs it has already seen
  - Count-min sketch: approximate tag counts
  - Reservoir sampler: uniform sample of the videos that passed

Usage: python src/streaming/simulator.py
"""
from collections import Counter
import random

import pyarrow.parquet as pq

from sketches import BloomFilter, CountMinSketch, ReservoirSampler

SOURCE = "data/processed/videos_v1"
DUP_RATE = 0.05  # share of videos that are re-sent later
MAX_DELAY = 5000  # a re-send arrives 1 to MAX_DELAY arrivals later
SEED = 42

# Load videos in arrival order.
table = pq.read_table(SOURCE, columns=["video_id", "tags", "published_at"])
table = table.sort_by([("published_at", "ascending"), ("video_id", "ascending")])
ids = table.column("video_id").to_pylist()
tags = table.column("tags").to_pylist()

# Build the arrival order: each video once, plus some re-sent later.
rng = random.Random(SEED)
arrivals = [(float(i), i) for i in range(len(ids))]
arrivals += [(i + rng.uniform(1, MAX_DELAY), i) for i in range(len(ids)) if rng.random() < DUP_RATE]
arrivals.sort()

bloom = BloomFilter(len(ids), fp_rate=0.01)
cms = CountMinSketch(epsilon=0.0001)
reservoir = ReservoirSampler(1000, seed=SEED)

# Ground truth, only to check the structures.
seen, exact_tags = set(), Counter()
dups_caught = dups_missed = new_dropped = 0

for _, i in arrivals:
    said_seen = bloom.add(ids[i])
    if ids[i] in seen:
        dups_caught += said_seen
        dups_missed += not said_seen
    else:
        seen.add(ids[i])
        exact_tags.update(tags[i])
        new_dropped += said_seen

    if not said_seen:  # new video: update the sketches
        for tag in tags[i]:
            cms.add(tag)
        reservoir.add(ids[i])

print(f"arrivals: {len(arrivals):,} ({len(ids):,} unique + {len(arrivals) - len(ids):,} duplicates)")
print(f"Bloom filter: {dups_caught:,} duplicates caught, {dups_missed:,} missed, "
      f"{new_dropped:,} new videos wrongly dropped, {bloom.size_kb:.0f} KB")
print(f"Reservoir: {len(reservoir.sample):,} sampled from {reservoir.seen:,} passed videos")
print(f"Count-min sketch ({cms.size_kb:.0f} KB), top 5 tags:")
print(f"  {'tag':<20} {'exact':>7} {'estimated':>10}")
for tag, count in exact_tags.most_common(5):
    print(f"  {tag:<20} {count:>7,} {cms.estimate(tag):>10,}")