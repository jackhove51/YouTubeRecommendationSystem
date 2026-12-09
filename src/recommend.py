"""Recommend videos and compare full TF-IDF, popularity, same-channel, and LSH.

Evaluation uses the same eligible queries and relevance rule for every method.
Use candidate pairs generated from the video dataset passed to --input.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
SAMPLE_PATH = PROJECT_FOLDER / "data/sample/videos_sample_100.parquet"
FULL_PATH = PROJECT_FOLDER / "data/processed/videos_v1"
PAIRS_PATH = PROJECT_FOLDER / "data/processed/lsh_candidate_pairs.parquet"
METHODS = ["tfidf", "popularity", "same_channel"]
REQUIRED_COLUMNS = ["video_id", "title", "text_clean", "view_count", "channel_id", "category_id"]
SCORE_DECIMALS = 10  # rounding stops float noise from defeating the ID tie-break


def load_videos(path):
    videos = pd.read_parquet(path, columns=REQUIRED_COLUMNS).reset_index(drop=True)

    if videos.empty:
        raise ValueError("The video dataset is empty")
    if videos["video_id"].isna().any() or videos["video_id"].duplicated().any():
        raise ValueError("Each video needs a unique video_id")
    return videos


def make_video_profiles(videos):
    # Every row is the L2-normalized TF-IDF profile of one video (CSR format).
    text = videos["text_clean"].fillna("").astype(str)
    return TfidfVectorizer().fit_transform(text).tocsr()


def top_k(positions, scores, video_ids, k):
    """Best k by score; equal scores are ordered by video ID so runs repeat."""
    if len(positions) == 0:
        return positions, scores.astype(float)
    scores = np.round(scores, SCORE_DECIMALS)
    if len(positions) > k:
        # Keep everything tied with the k-th best score, then sort only those.
        cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
        keep = scores >= cutoff
        positions, scores = positions[keep], scores[keep]
    order = np.lexsort((video_ids[positions], -scores))[:k]
    return positions[order], scores[order]


def recommend(videos, profiles, query, method, k, candidates=None):
    # If LSH supplied candidates, only score those rows.
    if candidates is None:
        choices = np.arange(len(videos))
    else:
        choices = candidates
    choices = choices[choices != query]

    if method == "same_channel":
        same_channel = videos["channel_id"].eq(videos.at[query, "channel_id"])
        choices = choices[same_channel.fillna(False).to_numpy()[choices]]

    if len(choices) == 0:
        return choices, np.empty(0)

    if method == "tfidf":
        # TF-IDF profiles have unit length, so the dot product is cosine similarity.
        query_profile = profiles[query].T
        if candidates is None:
            scores = (profiles @ query_profile).toarray().ravel()[choices]
        else:
            scores = (profiles[choices] @ query_profile).toarray().ravel()
    else:
        scores = videos["view_count"].to_numpy()[choices]

    return top_k(choices, scores, videos["video_id"].to_numpy(), k)


def calculate_metrics(ranked, relevant, k):
    hits = [int(video in relevant) for video in ranked]
    num_hits = sum(hits)

    # A hit higher in the list earns more credit.
    dcg = sum(hit / np.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal_hits = min(k, len(relevant))
    ideal_dcg = sum(1 / np.log2(rank + 2) for rank in range(ideal_hits))

    return {
        "precision": num_hits / k,
        "recall": num_hits / len(relevant),
        "ndcg": dcg / ideal_dcg,
    }


def load_lsh_lookup(path, videos, queries):
    # Read the pairs once. Save neighbors only for the videos we will query.
    video_ids = videos["video_id"].tolist()
    positions = {video_id: i for i, video_id in enumerate(video_ids)}
    query_ids = {video_ids[query] for query in queries}
    query_filter = (
        ds.field("video_id_1").isin(sorted(query_ids))
        | ds.field("video_id_2").isin(sorted(query_ids))
    )

    neighbors = defaultdict(set)
    pairs = ds.dataset(path, format="parquet")
    for batch in pairs.to_batches(
        columns=["video_id_1", "video_id_2"], filter=query_filter
    ):
        for left_id, right_id in zip(batch[0].to_pylist(), batch[1].to_pylist()):
            if left_id == right_id or left_id not in positions or right_id not in positions:
                continue
            if left_id in query_ids:
                neighbors[positions[left_id]].add(positions[right_id])
            if right_id in query_ids:
                neighbors[positions[right_id]].add(positions[left_id])

    lookup = {}
    for query, candidates in neighbors.items():
        lookup[query] = np.array(sorted(candidates), dtype=int)
    return lookup


def evaluate(videos, profiles, args, pairs_path):
    label_column = args.relevance + "_id"
    groups = videos.groupby(label_column).indices
    labels = videos[label_column].to_numpy()

    # Skip queries that have no other video with the same label.
    eligible = []
    for label, positions in groups.items():
        if len(positions) > 1:
            eligible.extend(positions)
    if not eligible:
        raise ValueError("There are no queries with another video in the same group.")

    rng = np.random.default_rng(args.seed)
    query_count = min(args.max_queries, len(eligible))
    queries = np.sort(rng.choice(sorted(eligible), size=query_count, replace=False))

    methods = ["tfidf", "popularity"]
    if args.relevance != "channel":
        methods.append("same_channel")

    lsh_lookup = None
    if pairs_path is not None:
        start = perf_counter()
        lsh_lookup = load_lsh_lookup(pairs_path, videos, queries)
        print(f"LSH pair setup: {perf_counter() - start:.3f} seconds")
        methods.append("tfidf_lsh")

    rows = []
    empty = np.array([], dtype=int)

    for i, query in enumerate(queries):
        relevant = set(groups[labels[query]]) - {query}
        rankings = {}
        # Change the order on every other query so TF-IDF is not always first.
        run_order = methods if i % 2 == 0 else methods[::-1]

        for method in run_order:
            start = perf_counter()
            if method == "tfidf_lsh":
                candidates = lsh_lookup.get(query, empty)
                ranked, _ = recommend(videos, profiles, query, "tfidf", args.k, candidates)
                compared = len(candidates)
            else:
                ranked, _ = recommend(videos, profiles, query, method, args.k)
                compared = len(videos) - 1 if method == "tfidf" else None
            ranking_ms = (perf_counter() - start) * 1000

            rankings[method] = set(ranked)
            scores = calculate_metrics(ranked, relevant, args.k)
            rows.append({
                "method": method,
                f"precision@{args.k}": scores["precision"],
                f"recall@{args.k}": scores["recall"],
                f"ndcg@{args.k}": scores["ndcg"],
                "mean_returned": len(ranked),
                "mean_videos_compared": compared,
                "empty_fraction": int(len(ranked) == 0),
                "mean_ranking_ms": ranking_ms,
            })

        if lsh_lookup is not None:
            overlap = len(rankings["tfidf"] & rankings["tfidf_lsh"]) / args.k
            for row in rows[-len(methods):]:
                if row["method"] == "tfidf_lsh":
                    row[f"overlap_with_full@{args.k}"] = overlap

    summary = pd.DataFrame(rows).groupby("method").mean().reindex(methods)
    summary.insert(0, "queries", query_count)
    return summary


def show_results(name, videos, positions, scores):
    headings = {
        "tfidf": "Full TF-IDF",
        "popularity": "Most viewed",
        "same_channel": "More from the same channel",
    }
    heading = headings.get(name, name)
    print(f"\n{heading}")

    if len(positions) == 0:
        if "LSH" in name:
            print("LSH found no candidate videos for this query.")
        else:
            print("No other videos from this channel were found.")
        return

    for rank, (position, score) in enumerate(zip(positions, scores), start=1):
        video = videos.iloc[position]

        if name in ("popularity", "same_channel"):
            detail = f"{score:,.0f} views"
        else:
            detail = f"Similarity: {score:.4f}"

        print(f"  {rank}. {video['title']} ({detail})")
        print(f"     https://www.youtube.com/watch?v={video['video_id']}")
        print(f"     Channel ID: {video['channel_id']}")


def show_evaluation(summary, k):
    method_names = {
        "tfidf": "Full TF-IDF",
        "popularity": "Popularity",
        "same_channel": "Same-channel",
        "tfidf_lsh": "LSH + TF-IDF",
    }

    table = pd.DataFrame(index=summary.index)
    table[f"Precision@{k}"] = summary[f"precision@{k}"].map("{:.1%}".format)
    table[f"Recall@{k}"] = summary[f"recall@{k}"].map("{:.4%}".format)
    table[f"NDCG@{k}"] = summary[f"ndcg@{k}"].map("{:.3f}".format)
    table["Avg. ranking time"] = summary["mean_ranking_ms"].map("{:.2f} ms".format)

    query_counts = summary["queries"].astype(int)
    empty_counts = (summary["empty_fraction"] * query_counts).round().astype(int)
    table["Queries with no results"] = (
        empty_counts.astype(str) + " of " + query_counts.astype(str)
    )
    table = table.rename(index=method_names).rename_axis("Method")
    print(table.to_string())

    if "tfidf_lsh" in summary.index:
        full = summary.loc["tfidf"]
        lsh = summary.loc["tfidf_lsh"]
        print(f"\nLSH overlap with full TF-IDF's top {k}: {lsh[f'overlap_with_full@{k}']:.1%}")
        print(f"LSH returned {lsh['mean_returned']:.2f} recommendations per query on average.")
        print(
            f"Average videos compared per query: {full['mean_videos_compared']:,.0f} "
            f"(full TF-IDF) vs. {lsh['mean_videos_compared']:,.2f} (LSH + TF-IDF)."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=SAMPLE_PATH)
    query_options = parser.add_mutually_exclusive_group()
    query_options.add_argument("--query-index", type=int, default=0)
    query_options.add_argument("--query-id")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=Path, help="LSH candidate pairs (Parquet)")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--relevance", choices=["category", "channel"], default="category")
    parser.add_argument("--max-queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be positive")
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max-queries must be positive")

    pairs_path = args.candidates
    if pairs_path is None and args.input.resolve() == FULL_PATH.resolve():
        pairs_path = PAIRS_PATH
    if pairs_path is not None and not pairs_path.exists():
        print(f"LSH candidate data was not found at {pairs_path}; skipping LSH.")
        pairs_path = None

    start = perf_counter()
    videos = load_videos(args.input)
    print(f"Loaded {len(videos):,} videos in {perf_counter() - start:.3f} s")
    start = perf_counter()
    videos["view_count"] = pd.to_numeric(videos["view_count"], errors="coerce").fillna(0)
    profiles = make_video_profiles(videos)
    print(f"TF-IDF and catalog setup: {perf_counter() - start:.3f} s")
    empty_profiles = (profiles.getnnz(axis=1) == 0).sum()
    if empty_profiles:
        print(f"Warning: {empty_profiles:,} videos have empty TF-IDF profiles.")

    if args.evaluate:
        summary = evaluate(videos, profiles, args, pairs_path)
        print(f"Relevance: same {args.relevance}; metrics at k={args.k}")
        if args.relevance == "channel":
            print("(same_channel skipped: it would be graded on its own ranking rule)")
        print("Ranking time includes candidate lookup, scoring, and sorting.")
        show_evaluation(summary, args.k)
        return

    if args.query_id is not None:
        matches = np.flatnonzero(videos["video_id"].eq(args.query_id))
        if matches.size == 0:
            parser.error(f"Unknown video ID: {args.query_id}")
        query = int(matches[0])
    else:
        query = args.query_index
        if not 0 <= query < len(videos):
            parser.error(f"--query-index must be between 0 and {len(videos) - 1}")

    print(f"Query: {videos.at[query, 'title']} ({videos.at[query, 'video_id']})")
    for method in METHODS:
        positions, scores = recommend(videos, profiles, query, method, args.k)
        show_results(method, videos, positions, scores)

    if pairs_path is not None:
        lookup = load_lsh_lookup(pairs_path, videos, [query])
        candidates = lookup.get(query, np.empty(0, dtype=np.intp))
        positions, scores = recommend(videos, profiles, query, "tfidf", args.k, candidates)
        show_results(f"TF-IDF among {len(candidates)} LSH candidates", videos, positions, scores)


if __name__ == "__main__":
    main()