"""
Evaluates the streaming structures on videos_v[n]:
  - Reservoir sampler: uniformity check
  - Bloom filter: false-negative and false-positive rates at several targets
  - Count-min sketch: error vs exact counts for channels and tags

Usage: python src/streaming/evaluate_sketches.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import pyarrow.parquet as pq
import random
import string
import time

from sketches import BloomFilter, CountMinSketch, ReservoirSampler


def load_stream(source: str) -> dict:
    table = pq.read_table(source, columns=["video_id", "channel_id", "tags", "published_at"])
    table = table.sort_by([("published_at", "ascending"), ("video_id", "ascending")])
    return table.to_pydict()


def eval_reservoir() -> None:
    print("\nReservoir sampler: uniformity")
    n, k, trials = 10, 3, 30_000
    hits = Counter()
    for t in range(trials):
        r = ReservoirSampler(k, seed=t)
        for i in range(n):
            r.add(i)
        hits.update(r.sample)
    expected = trials * k / n
    worst = max(abs(hits[i] - expected) / expected for i in range(n))
    print(f"stream of {n}, k={k}, {trials:,} trials: each item should be picked "
          f"~{expected:,.0f} times")
    print(f"  observed min/max: {min(hits.values()):,} / {max(hits.values()):,} "
          f"(worst deviation {worst:.1%})")


def eval_bloom(video_ids: list[str]) -> None:
    print("\nBloom filter: video IDs")
    real = set(video_ids)
    rng = random.Random(0)
    alphabet = string.ascii_letters + string.digits + "-_"
    negatives: list[str] = []
    while len(negatives) < 100_000:  # IDs that are definitely not in the stream
        s = "".join(rng.choices(alphabet, k=11))
        if s not in real:
            negatives.append(s)

    print(f"{len(video_ids):,} IDs inserted, {len(negatives):,} absent IDs queried")
    print(f"{'target FP':<10} {'bits/item':<10} {'hashes':<7} {'size KB':<9} "
          f"{'false neg':<10} {'measured FP':<12} {'theory FP':<10}")
    for p in (0.1, 0.01, 0.001):
        bf = BloomFilter(len(video_ids), p)
        t0 = time.perf_counter()
        for v in video_ids:
            bf.add(v)
        elapsed = time.perf_counter() - t0
        false_neg = sum(v not in bf for v in video_ids)
        measured = sum(v in bf for v in negatives) / len(negatives)
        print(f"{p:<10} {bf.num_bits / len(video_ids):<10.1f} {bf.num_hashes:<7} "
              f"{bf.size_kb:<9.0f} {false_neg:<10} {measured:<12.5f} "
              f"{bf.expected_fp_rate():<10.5f}  ({elapsed:.1f}s)")


def eval_cms(name: str, items: list[str]) -> None:
    exact = Counter(items)
    n = len(items)
    print(f"\nCount-min sketch: {name} (N={n:,}, distinct={len(exact):,})")
    print(f"{'epsilon':<9} {'width x depth':<14} {'size KB':<9} {'underest':<9} "
          f"{'mean err':<9} {'max err':<8} {'bound':<8} {'over bound':<11}")
    for eps in (0.01, 0.001, 0.0001):
        cms = CountMinSketch(epsilon=eps, delta=0.01)
        for it in items:
            cms.add(it)
        errors = [cms.estimate(k) - c for k, c in exact.items()]
        bound = eps * n
        print(f"{eps:<9} {cms.width}x{cms.depth:<8} {cms.size_kb:<9.0f} "
              f"{sum(e < 0 for e in errors):<9} {sum(errors) / len(errors):<9.2f} "
              f"{max(errors):<8} {bound:<8.0f} {sum(e > bound for e in errors) / len(errors):<11.4f}")

    cms = CountMinSketch(epsilon=0.001, delta=0.01)
    for it in items:
        cms.add(it)
    top = exact.most_common(10)
    print("top 10 (exact vs estimated, eps=0.001):")
    for k, c in top:
        print(f"  {k[:40]:<42} {c:>7,} {cms.estimate(k):>7,}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/processed/videos_v1")
    args = parser.parse_args()

    stream = load_stream(args.source)
    video_ids = stream["video_id"]
    print(f"Loaded {len(video_ids):,} videos from {args.source}")

    eval_reservoir()
    eval_bloom(video_ids)
    eval_cms("channel_id", stream["channel_id"])
    eval_cms("tags", [t for tags in stream["tags"] for t in tags])


if __name__ == "__main__":
    main()