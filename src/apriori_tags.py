"""Find tags that often appear together in YouTube videos."""

import argparse
from fractions import Fraction
from itertools import combinations
from math import ceil
from pathlib import Path

import pyarrow.dataset as ds


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
SAMPLE_PATH = PROJECT_FOLDER / "data/sample/videos_sample_100.parquet"


def read_tags(path):
    # For each tag, keep the row numbers of the videos that have it.
    videos_by_tag = {}
    total_videos = 0
    tagged_videos = 0
    dataset = ds.dataset(path, format="parquet")

    for batch in dataset.to_batches(columns=["tags"]):
        for tags in batch.column(0).to_pylist():
            clean_tags = set()
            for tag in tags or []:
                tag = tag.strip().lower() if tag else ""
                if tag:
                    clean_tags.add(tag)

            if clean_tags:
                tagged_videos += 1
            for tag in clean_tags:
                videos_by_tag.setdefault(tag, set()).add(total_videos)
            total_videos += 1

    return videos_by_tag, total_videos, tagged_videos


def find_frequent_tags(videos_by_tag, min_count, max_len):
    # Step 1: Keep single tags that appear in enough videos.
    single_tags = {}
    for tag, video_rows in videos_by_tag.items():
        if len(video_rows) >= min_count:
            single_tags[(tag,)] = len(video_rows)

    results = {1: single_tags}
    if max_len == 1 or not single_tags:
        return results

    # Step 2: Pair only frequent tags. Shared rows contain both tags.
    pairs = {}
    frequent_tags = sorted(tag[0] for tag in single_tags)
    for first, second in combinations(frequent_tags, 2):
        shared = videos_by_tag[first] & videos_by_tag[second]
        if len(shared) >= min_count:
            pairs[(first, second)] = shared

    results[2] = {tags: len(rows) for tags, rows in pairs.items()}
    if max_len == 2 or not pairs:
        return results

    # Step 3: Join pairs with the same first tag to make triples.
    partners = {}
    for first, second in pairs:
        partners.setdefault(first, []).append(second)

    triples = {}
    for first, other_tags in partners.items():
        for second, third in combinations(sorted(other_tags), 2):
            # Apriori rule: all three pairs must already be frequent.
            # The first two pairs already passed when we built partners.
            if (second, third) not in pairs:
                continue

            shared = pairs[(first, second)] & videos_by_tag[third]
            if len(shared) >= min_count:
                triples[(first, second, third)] = len(shared)

    results[3] = triples
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SAMPLE_PATH)
    parser.add_argument("--min-support", type=Fraction, default=Fraction("0.03"))
    parser.add_argument("--max-len", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    if not 0 < args.min_support <= 1:
        parser.error("--min-support must be greater than 0 and at most 1.")
    if args.top_n < 1:
        parser.error("--top-n must be positive.")
    if not args.input.exists():
        parser.error(f"Dataset not found: {args.input}")

    videos_by_tag, total_videos, tagged_videos = read_tags(args.input)
    if total_videos == 0:
        parser.error("The dataset has no videos.")

    # Use all videos as the denominator, including videos with no tags.
    min_count = ceil(args.min_support * total_videos)
    print(f"Videos: {total_videos:,} total, {tagged_videos:,} with tags")
    print(f"Minimum support: {float(args.min_support):.2%} ({min_count:,} videos)")
    print("Support = videos containing all tags in the set / all videos.")

    results = find_frequent_tags(videos_by_tag, min_count, args.max_len)
    total_itemsets = 0
    for size, counts in results.items():
        total_itemsets += len(counts)
        print(f"\n{size}-tag itemsets: {len(counts):,} frequent")
        top_itemsets = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for tags, count in top_itemsets[:args.top_n]:
            support = count / total_videos
            print(f"  {', '.join(tags)} | {count:,} videos | {support:.2%}")

    print(f"\nTotal frequent itemsets: {total_itemsets:,}")


if __name__ == "__main__":
    main()
