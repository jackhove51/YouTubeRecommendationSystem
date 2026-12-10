"""
Builds nested, seeded subsets of videos_v1 for the scaling study, plus the
2025 slice used for exact ground truth. videos_v1 is read-only: nothing here
writes inside it.

Outputs (data/processed/subsets/):
    videos_v1_1k.parquet, videos_v1_10k.parquet, videos_v1_100k.parquet
    videos_v1_2025.parquet, videos_v1_cat23.parquet (videos in category 23: Comedy)
    manifest.json

Usage: python src/make_subsets.py [--source data/processed/videos_v1] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from clean import PA_SCHEMA

OUT_DIR = Path("data/processed/subsets")
SIZES = {"1k": 1_000, "10k": 10_000, "100k": 100_000}
GROUND_TRUTH_YEAR = 2025

CATEGORY_ID = "23"


def write(table: pa.Table, name: str) -> Path:
    path = OUT_DIR / f"videos_v1_{name}.parquet"
    pq.write_table(table, path)
    print(f"  {path.name}: {table.num_rows:,} rows, {path.stat().st_size / 1e6:.1f} MB")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/processed/videos_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"{source} not found.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(source).select(PA_SCHEMA.names).cast(PA_SCHEMA)
    total = table.num_rows
    print(f"Read {total:,} rows from {source}")

    # Sort, then shuffle once: prefixes of this order are nested subsets.
    ids = sorted(table.column("video_id").to_pylist())
    random.Random(args.seed).shuffle(ids)

    manifest = {"source": str(source), "seed": args.seed,
                "full_rows": total, "subsets": {}}
    previous: set[str] = set()

    for label, size in SIZES.items():
        if size > total:
            print(f"  skipping {label}: only {total:,} rows available")
            continue
        chosen = set(ids[:size])
        assert previous <= chosen, f"{label} does not contain the smaller subset"
        previous = chosen

        mask = pa.array([v in chosen for v in table.column("video_id").to_pylist()])
        subset = table.filter(mask).sort_by("video_id")
        assert subset.num_rows == size
        write(subset, label)
        manifest["subsets"][label] = size

    # Year slice for exact all-pairs ground truth (about 48M pairs at 9,841 rows).
    year_slice = table.filter(pc.equal(table.column("publish_year"), GROUND_TRUTH_YEAR))
    write(year_slice.sort_by("video_id"), str(GROUND_TRUTH_YEAR))
    manifest["subsets"][str(GROUND_TRUTH_YEAR)] = year_slice.num_rows
    
    # Single-category subset: every video in one category (no sampling).
    cat_mask = pc.equal(table.column("category_id"), CATEGORY_ID)
    cat_subset = table.filter(cat_mask).sort_by("video_id")
    name = f"cat{CATEGORY_ID}"
    write(cat_subset, name)
    manifest["subsets"][name] = cat_subset.num_rows
    manifest["category_id"] = CATEGORY_ID

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote manifest. 'Full' = {source} ({total:,} rows).")


if __name__ == "__main__":
    main()