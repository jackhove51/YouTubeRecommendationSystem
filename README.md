# YouTubeRecommendationSystem
CIS5570 Group Project



python3 -m pip install -r requirements.txt
python3 src/recommend.py


Run on the full dataset or another file
python3 src/recommend.py --input data/processed/videos_v1 --query-id aJOTlE1K90k


if subset available
python3 src/recommend.py --input data/processed/subsets/videos_v1_1k.parquet --query-index 0


Evaluate recommendation quality and runtime
python3 src/recommend.py --input data/processed/videos_v1 --evaluate --relevance category --k 5 --max-queries 100 --seed 42