"""Optional MovieLens 32M metadata catalog and cautious 1M identity mapping."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

YEAR_PATTERN = re.compile(r"\s*\((\d{4})\)\s*$")

def split_title_year(title: str) -> tuple[str, int | None]:
    """Return a title without trailing release year and the parsed year when present."""
    value = str(title).strip()
    match = YEAR_PATTERN.search(value)
    return (value[:match.start()].strip(), int(match.group(1))) if match else (value, None)

def normalise_title(value: str) -> str:
    """Conservative normalization used only as a documented fallback identity key."""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return re.sub(r"\s+", " ", text)

def expanded_catalog_available(raw_dir: Path) -> bool:
    return (raw_dir / "movies.csv").exists() and (raw_dir / "links.csv").exists()

def load_expanded_catalog(raw_dir: Path, ml1_movies: pd.DataFrame) -> pd.DataFrame:
    """Load 32M metadata and map to 1M only on unambiguous title/year matches.

    1M does not ship external IDs. Therefore this deliberately never assumes the
    two datasets' MovieLens IDs have the same meaning; ambiguous title/year keys
    remain unmapped instead of risking a false identity.
    """
    if not expanded_catalog_available(raw_dir):
        raise FileNotFoundError("Expanded catalog metadata is unavailable. Run `python scripts/download_expanded_catalog.py`.")
    movies = pd.read_csv(raw_dir / "movies.csv", dtype={"movieId": "int64", "title": "string", "genres": "string"})
    links = pd.read_csv(raw_dir / "links.csv", dtype={"movieId": "int64", "imdbId": "Int64", "tmdbId": "Int64"})
    for frame in (movies, ml1_movies):
        parsed = frame.title.map(split_title_year)
        frame["_normalized_title"] = parsed.map(lambda item: normalise_title(item[0]))
        frame["_release_year"] = parsed.map(lambda item: item[1]).astype("Int64")
    right_keys = movies.groupby(["_normalized_title", "_release_year"], dropna=False).movieId.agg(list)
    left_keys = ml1_movies.groupby(["_normalized_title", "_release_year"], dropna=False).movie_id.agg(list)
    mapping: dict[tuple[str, int | None], int] = {}
    for key, left_ids in left_keys.items():
        right_ids = right_keys.get(key, [])
        if len(left_ids) == 1 and len(right_ids) == 1:
            mapping[key] = int(left_ids[0])
    catalog = movies.merge(links, on="movieId", how="left")
    catalog["catalog_movie_id"] = catalog.movieId.map(lambda value: f"ml32m:{int(value)}")
    catalog["ml1m_movie_id"] = [mapping.get(key) for key in zip(catalog["_normalized_title"], catalog["_release_year"])]
    catalog["ml1m_movie_id"] = catalog.ml1m_movie_id.astype("Int64")
    catalog = catalog.rename(columns={"movieId": "ml32m_movie_id", "title": "title", "genres": "genres", "_release_year": "release_year"})
    return catalog[["catalog_movie_id", "ml32m_movie_id", "ml1m_movie_id", "imdbId", "tmdbId", "title", "release_year", "genres"]].copy()

def map_local_history_to_expanded(history: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Translate persisted 1M ratings to expanded canonical IDs where known."""
    mapping = catalog.dropna(subset=["ml1m_movie_id"]).drop_duplicates("ml1m_movie_id").set_index("ml1m_movie_id").catalog_movie_id
    result = history.copy()
    result["movie_id"] = result.movie_id.map(mapping)
    return result.dropna(subset=["movie_id"]).copy()

def catalog_stats(catalog: pd.DataFrame) -> dict:
    years = catalog.release_year.dropna().astype(int)
    return {
        "movies": int(len(catalog)), "minimum_release_year": int(years.min()), "maximum_release_year": int(years.max()),
        "movies_after_2000": int((years > 2000).sum()), "movies_after_2010": int((years > 2010).sum()),
        "mapped_to_ml1m": int(catalog.ml1m_movie_id.notna().sum()), "unmapped": int(catalog.ml1m_movie_id.isna().sum()),
        "by_decade": {str(decade): int(((years // 10) * 10 == decade).sum()) for decade in sorted(((years // 10) * 10).unique())},
    }
