"""Build the optional expanded discovery catalog without changing 1M models."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.catalog import catalog_stats, load_expanded_catalog
from src.config import ARTIFACTS, DATA_EXPANDED, DATA_PROCESSED
from src.models import ContentRecommender

def main() -> None:
    ml1_movies = pd.read_csv(DATA_PROCESSED / "movies_clean.csv")
    catalog = load_expanded_catalog(DATA_EXPANDED, ml1_movies)
    catalog.to_csv(DATA_PROCESSED / "expanded_catalog.csv", index=False)
    content = ContentRecommender(catalog.rename(columns={"catalog_movie_id": "movie_id"})[["movie_id", "title", "genres"]])
    joblib.dump(content, ARTIFACTS / "expanded_content_model.joblib")
    stats = catalog_stats(catalog)
    (ARTIFACTS / "expanded_catalog_metadata.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
