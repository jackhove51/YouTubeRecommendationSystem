# YouTubeRecommendationSystem

CIS5570 Group Project: Scalable content-based recommendation system for YouTube videos, using TF-IDF, LSH (minhash + banding), frequent itemsets (A-Priori), and streaming structures (Bloom filter, count-min sketch, reservoir sampling)

**Run every commmand from the repo root**

## Setup

Clone the repo and install requirements:
`python -m pip install -r requirements.txt`

## Demo Without Downloading Data

The repo includes a 100-video sample, so the following work:
```
python src/recommend.py
python src/apriori_tags.py
```

The remaining steps require downloading the full `videos_v1` dataset

## Getting the Data

Since the dataset is too large to store in GitHub, we have provided the below instructions to download the same dataset used across this project:

1. Download `videos_v1.zip` from the latest Github release
2. Unzip into `data/processed/` so the folder `data/processed/videos_v1` exists

To verify successful download, run the following:

```
python -c "import pyarrow.parquet as pq; print(pq.read_table('data/processed/videos_v1').num_rows)"
```
 
With the team's dataset this prints `121364`.

## Build Subsets

```
python src/make_subsets.py
```
 
Writes to `data/processed/subsets/`: nested random subsets `1k`, `10k`, `100k` (seed 42), the 2025 slice (9,841 videos), the Comedy category (`cat23`, 10,428 videos), and `manifest.json`. `videos_v1` is never modified.

## Frequent Tag Combinations (A-Priori)

```
python src/apriori_tags.py --input data/processed/videos_v1
```
 
Options: `--min-support 0.03` (fraction of all videos), `--max-len 3` (1 to 3 tags), `--top-n 10`.

## LSH candidate pairs (Spark)
 
```
python src/lsh_pipeline.py
```
 
Reads `videos_v1`, builds 4-character shingles and 100-hash MinHash signatures, bands them (20 bands x 5 rows, threshold about 0.55), and writes `data/processed/lsh_candidate_pairs.parquet`.
 
**Windows:** `lsh_pipeline.py` uses `C:\hadoop` automatically if `C:\hadoop\bin\winutils.exe` exists (or if `HADOOP_HOME` points elsewhere). Install winutils for your PySpark's Hadoop version if Spark fails on writes.

## Recommendations and evaluation
 
```
# recommendations for one video: TF-IDF, popularity, same channel (and LSH candidates if the pairs file exists)
python src/recommend.py --input data/processed/videos_v1 --query-id aJOTlE1K90k
 
# on a subset
python src/recommend.py --input data/processed/subsets/videos_v1_1k.parquet --query-index 0
 
# Precision@k, Recall@k, NDCG@k and ranking time for every method
python src/recommend.py --input data/processed/videos_v1 --evaluate --relevance category --k 5 --max-queries 100 --seed 42
```
 
`--relevance` is `category` or `channel` (a video is relevant if it shares that label with the query). The LSH + TF-IDF row appears only when `data/processed/lsh_candidate_pairs.parquet` exists, which only matches `videos_v1`; use `--candidates PATH` for pairs built from another dataset.

## Exact Jaccard ground truth (Spark)
 
```
python src/jaccard_ground_truth.py
python src/targeted_jaccard_ground_truth.py
```
 
- `jaccard_ground_truth.py`: exact all-pairs Jaccard on the first 1,000 videos of the Comedy subset (`LIMIT_VIDEOS` in the file), written to `data/processed/exact_ground_truth.parquet`.
- `targeted_jaccard_ground_truth.py`: for the most-viewed video in each category, the 5 most similar videos in the whole corpus by exact Jaccard. Writes `.txt` and Parquet files to `data/processed/recommendations/`. Uses `data/reference/categories.json` for category names.
 
Note: Both scripts set `HADOOP_HOME` to `C:/hadoop` unconditionally. On macOS or Linux, delete those two `os.environ[...]` lines before running them.

## Streaming (Bloom filter, count-min sketch, reservoir sampling, LSH matching)
 
```
python src/streaming/evaluate_sketches.py  # accuracy of each structure against exact answers
python src/streaming/simulator.py  # replay videos in published_at order with 5% duplicates
python src/streaming/benchmark.py  # scaling run, writes results/scaling_streaming.csv
python src/streaming/lsh_stream.py  # LSH matching on the stream (defaults to the 10k subset)
python src/streaming/lsh_stream.py data/processed/subsets/videos_v1_100k.parquet
python src/streaming/lsh_stream.py data/processed/videos_v1
```
 
`lsh_stream.py` uses the same MinHash and banding code as `lsh_pipeline.py` (importing it does not start Spark); for each arriving video it reports candidates among earlier videos.
The full 121k run took about 10 minutes (about 4.8 ms per video) on a 6-core laptop.

## Repository Layout
 
```
src/
  collect.py                       YouTube API collection (Kaggle IDs, fetch, channel expansion)
  clean.py                         raw API items -> processed schema, English filter, sample
  schema.py                        shared Spark schemas
  make_subsets.py                  nested scaling subsets, 2025 slice, Comedy subset
  recommend.py                     TF-IDF, popularity, same-channel, LSH re-ranking, evaluation
  apriori_tags.py                  frequent tag combinations
  lsh_pipeline.py                  MinHash + LSH banding on Spark
  jaccard_ground_truth.py          exact all-pairs Jaccard (small subset)
  targeted_jaccard_ground_truth.py exact top-5 similar videos per category target
  streaming/                       sketches, simulator, benchmark, LSH stream matching
data/
  sample/                          100-video sample (committed)
  reference/categories.json        video category names (committed)
  raw/ seeds/ kaggle/ processed/   generated locally, not committed
results/scaling_streaming.csv      streaming scaling results
```

## Notes
 
- Everything under `data/` except `sample/` and `reference/` is git-ignored.
- The dataset is English-only (the API language tag, or `langdetect` on the title and description when the tag is missing).

## How we collected the data (videos_v1)

1. Created an `.env` file in the repo root containing `YOUTUBE_API_KEY=...`.
2. Downloaded the [Kaggle trending-video IDs](https://www.kaggle.com/datasets/datasnaek/youtube-new) (about 184k unique) and the category list:
 
   ```
   python src/collect.py download-kaggle --seed
   python src/collect.py categories
   ```
3. Fetched metadata for the seed IDs. Reran until `status` shows `Left to fetch: 0`:
 
   ```
   python src/collect.py fetch
   python src/collect.py status
   ```
4. Cleaned once to get the list of English channels:
 
   ```
   python src/clean.py
   ```
5. Grew the dataset with uploads from English channels, then fetched them. Repeated until the cleaning report showed `kept` of 100,000 or more:
 
   ```
   python src/collect.py expand-channels --channels-file data/seeds/english_channels.txt --max-channels 300 --pages-per-channel 2
   python src/collect.py fetch --max-videos 100000
   python src/clean.py
   ```
6. Wrote the final processed dataset:
 
   ```
   python src/clean.py --full
   ```
 
   This writes `data/processed/videos_v1/` (partitioned by `publish_year`) and the cleaning report `data/processed/videos_v1_report.json`.