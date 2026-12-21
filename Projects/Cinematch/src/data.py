"""MovieLens 1M loading and validation with explicit data-quality reporting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIE_COLUMNS = ["movie_id", "title", "genres"]
USER_COLUMNS = ["user_id", "gender", "age", "occupation", "zip_code"]

@dataclass
class DataQuality:
    ratings_before: int
    ratings_after: int
    duplicate_pairs_removed: int
    invalid_ratings: int
    unknown_movies: int
    unknown_users: int

def required_files(raw_dir: Path) -> Dict[str, Path]:
    return {name: raw_dir / name for name in ("ratings.dat", "movies.dat", "users.dat")}

def assert_raw_files(raw_dir: Path) -> None:
    missing = [str(path) for path in required_files(raw_dir).values() if not path.exists()]
    if missing:
        raise FileNotFoundError("MovieLens 1M files are missing: " + ", ".join(missing) + ". Run `python scripts/download_data.py`.")

def load_raw_data(raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read GroupLens double-colon files without losing title encoding or timestamps."""
    assert_raw_files(raw_dir)
    files = required_files(raw_dir)
    ratings = pd.read_csv(files["ratings.dat"], sep="::", engine="python", names=RATING_COLUMNS, encoding="latin-1")
    movies = pd.read_csv(files["movies.dat"], sep="::", engine="python", names=MOVIE_COLUMNS, encoding="latin-1")
    users = pd.read_csv(files["users.dat"], sep="::", engine="python", names=USER_COLUMNS, encoding="latin-1")
    return ratings, movies, users

def validate_and_clean(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DataQuality]:
    """Validate IDs and ratings; retain the latest record for any repeated user/movie pair.

    MovieLens 1M is expected to have no duplicate pairs. If a duplicate is encountered,
    retaining its latest timestamp is deterministic and preserves the newest preference.
    """
    for frame, expected, name in ((ratings, RATING_COLUMNS, "ratings"), (movies, MOVIE_COLUMNS, "movies"), (users, USER_COLUMNS, "users")):
        if list(frame.columns) != expected:
            raise ValueError(f"Unexpected {name} columns: {list(frame.columns)}")
    ratings_before = len(ratings)
    ratings = ratings.copy()
    movies = movies.copy()
    users = users.copy()
    for col in ("user_id", "movie_id", "rating", "timestamp"):
        ratings[col] = pd.to_numeric(ratings[col], errors="coerce")
    invalid_rating_mask = ratings[["user_id", "movie_id", "rating", "timestamp"]].isna().any(axis=1) | ~ratings["rating"].between(1, 5)
    invalid_ratings = int(invalid_rating_mask.sum())
    ratings = ratings.loc[~invalid_rating_mask].astype({"user_id": "int64", "movie_id": "int64", "rating": "float64", "timestamp": "int64"})
    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="raise").astype("int64")
    users["user_id"] = pd.to_numeric(users["user_id"], errors="raise").astype("int64")
    unknown_movies = int((~ratings.movie_id.isin(movies.movie_id)).sum())
    unknown_users = int((~ratings.user_id.isin(users.user_id)).sum())
    ratings = ratings[ratings.movie_id.isin(movies.movie_id) & ratings.user_id.isin(users.user_id)]
    before_dedupe = len(ratings)
    ratings = ratings.sort_values(["user_id", "movie_id", "timestamp"]).drop_duplicates(["user_id", "movie_id"], keep="last")
    quality = DataQuality(ratings_before, len(ratings), before_dedupe - len(ratings), invalid_ratings, unknown_movies, unknown_users)
    return ratings.reset_index(drop=True), movies.drop_duplicates("movie_id").reset_index(drop=True), users.drop_duplicates("user_id").reset_index(drop=True), quality

def save_processed(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(output_dir / "ratings_clean.csv", index=False)
    movies.to_csv(output_dir / "movies_clean.csv", index=False)
    users.to_csv(output_dir / "users_clean.csv", index=False)

