"""Reproducible temporal splits and feature-ready transformations."""
from __future__ import annotations
from typing import Tuple
import pandas as pd

def parse_genres(value: str) -> list[str]:
    """Split only MovieLens's pipe delimiter, preserving Film-Noir and Sci-Fi."""
    return [] if pd.isna(value) or value == "(no genres listed)" else [part.strip() for part in value.split("|") if part.strip()]

def chronological_split(ratings: pd.DataFrame, train_fraction: float = .7, validation_fraction: float = .1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each user's oldest interactions into train/validation/test without leakage.

    Users with fewer than five interactions remain in training: they cannot provide a
    meaningful chronological held-out set.
    """
    pieces = {"train": [], "validation": [], "test": []}
    for _, group in ratings.sort_values(["user_id", "timestamp", "movie_id"]).groupby("user_id", sort=False):
        count = len(group)
        if count < 5:
            pieces["train"].append(group)
            continue
        n_train = max(1, int(count * train_fraction))
        n_val = max(1, int(count * validation_fraction))
        n_val = min(n_val, count - n_train - 1)
        pieces["train"].append(group.iloc[:n_train])
        pieces["validation"].append(group.iloc[n_train:n_train + n_val])
        pieces["test"].append(group.iloc[n_train + n_val:])
    return tuple(pd.concat(pieces[name], ignore_index=True) if pieces[name] else ratings.iloc[0:0].copy() for name in ("train", "validation", "test"))

def build_eda(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    users, movie_count = ratings.user_id.nunique(), ratings.movie_id.nunique()
    return {
        "ratings": int(len(ratings)), "users": int(users), "movies_rated": int(movie_count),
        "catalog_movies": int(len(movies)), "mean_rating": float(ratings.rating.mean()),
        "sparsity": float(1 - len(ratings) / (users * movie_count)),
        "ratings_per_user_median": float(ratings.groupby("user_id").size().median()),
        "ratings_per_movie_median": float(ratings.groupby("movie_id").size().median()),
    }

