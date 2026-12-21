"""Trainable recommendation models; no model is fit during Streamlit startup."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
# Many small per-user vector products are used during ranking. One BLAS worker
# avoids repeated thread-pool overhead while preserving numerical results.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Surprise creates a default dataset cache at import time. Keep it project-local so
# restricted Windows profiles do not prevent importing the trained-model API.
os.environ.setdefault("SURPRISE_DATA_FOLDER", str(Path(__file__).resolve().parents[1] / ".surprise_data"))
from surprise import Dataset, Reader, SVD

def genre_tokenizer(text: str) -> list[str]:
    return [token.strip().lower() for token in str(text).split("|") if token.strip() and token != "(no genres listed)"]

@dataclass
class PopularityModel:
    scores: pd.Series
    global_mean: float
    minimum_count: float

    @classmethod
    def fit(cls, ratings: pd.DataFrame, quantile: float = .6) -> "PopularityModel":
        grouped = ratings.groupby("movie_id").rating.agg(["mean", "count"])
        global_mean = float(ratings.rating.mean())
        minimum_count = float(grouped["count"].quantile(quantile))
        scores = (grouped["count"] / (grouped["count"] + minimum_count) * grouped["mean"] + minimum_count / (grouped["count"] + minimum_count) * global_mean)
        return cls(scores.sort_values(ascending=False), global_mean, minimum_count)

    def recommend(self, seen: Iterable[int], k: int = 10) -> pd.DataFrame:
        return self.scores.drop(index=list(seen), errors="ignore").head(k).rename("score").reset_index()

class ContentRecommender:
    """TF-IDF genre features and weighted per-user cosine profiles."""
    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.drop_duplicates("movie_id").copy().reset_index(drop=True)
        self.movie_ids = self.movies.movie_id.to_numpy()
        self.index_by_movie = {movie_id: idx for idx, movie_id in enumerate(self.movie_ids)}
        self.vectorizer = TfidfVectorizer(tokenizer=genre_tokenizer, token_pattern=None, lowercase=False, norm="l2")
        self.features = self.vectorizer.fit_transform(self.movies.genres.fillna(""))

    def profile(self, ratings: pd.DataFrame):
        positions, weights = [], []
        for row in ratings[["movie_id", "rating"]].itertuples(index=False):
            idx = self.index_by_movie.get(row.movie_id)
            weight = float(row.rating) - 3.0
            if idx is not None and weight != 0:
                positions.append(idx); weights.append(weight)
        if not positions or not any(weight > 0 for weight in weights):
            return None
        profile = np.asarray(self.features[positions].T.dot(np.asarray(weights))).reshape(1, -1)
        if not np.any(profile):
            return None
        return normalize(profile)

    def score_all(self, ratings: pd.DataFrame) -> np.ndarray | None:
        profile = self.profile(ratings)
        return None if profile is None else np.asarray(self.features.dot(profile.T)).ravel()

    def recommend(self, ratings: pd.DataFrame, k: int = 10) -> pd.DataFrame:
        scores = self.score_all(ratings)
        if scores is None:
            return pd.DataFrame(columns=["movie_id", "score"])
        seen = set(ratings.movie_id)
        frame = pd.DataFrame({"movie_id": self.movie_ids, "score": scores})
        return frame[~frame.movie_id.isin(seen)].nlargest(k, "score").reset_index(drop=True)

    def similar_movies(self, movie_id: int, k: int = 10) -> pd.DataFrame:
        idx = self.index_by_movie.get(movie_id)
        if idx is None:
            return pd.DataFrame(columns=["movie_id", "score"])
        scores = np.asarray(self.features.dot(self.features[idx].T).todense()).ravel()
        scores[idx] = -np.inf
        return pd.DataFrame({"movie_id": self.movie_ids, "score": scores}).nlargest(k, "score").reset_index(drop=True)

def fit_svd(ratings: pd.DataFrame, params: dict) -> SVD:
    """Fit Surprise's biased SGD matrix-factorisation SVD on known ratings only."""
    if ratings.empty:
        raise ValueError("Cannot train SVD without ratings.")
    reader = Reader(rating_scale=(1, 5))
    dataset = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]].astype({"user_id": str, "movie_id": str}), reader)
    model = SVD(**params)
    return model.fit(dataset.build_full_trainset())

@dataclass(frozen=True)
class SVDCatalog:
    """A catalog indexed once against a fitted Surprise training set.

    Preparing this mapping once prevents repeated raw-ID conversion while keeping
    Surprise's biased SVD equation and rating-scale clipping unchanged.
    """
    movie_ids: np.ndarray
    inner_items: np.ndarray
    known_items: np.ndarray

def prepare_svd_catalog(model: SVD, movie_ids: Iterable[int]) -> SVDCatalog:
    ids = np.asarray(list(movie_ids), dtype=int)
    inner = np.full(len(ids), -1, dtype=int)
    for position, movie_id in enumerate(ids):
        try:
            inner[position] = model.trainset.to_inner_iid(str(movie_id))
        except ValueError:
            pass
    return SVDCatalog(ids, inner, inner >= 0)

def svd_catalog_scores(model: SVD, user_id: int | str, catalog: SVDCatalog) -> np.ndarray:
    """Vectorized biased-SVD scores for a prepared catalog."""
    global_mean = float(model.trainset.global_mean)
    try:
        inner_user = model.trainset.to_inner_uid(str(user_id))
        user_vector = model.pu[inner_user]
        user_bias = float(model.bu[inner_user])
    except ValueError:
        inner_user = None
        user_vector = None
        user_bias = 0.0
    # Surprise's SVD backs off to mu + user bias for an unknown item and to
    # mu + item bias for an unknown user. Mirror that behavior exactly.
    scores = np.full(len(catalog.movie_ids), global_mean + user_bias, dtype=float)
    positions = np.flatnonzero(catalog.known_items)
    if len(positions):
        inner_items = catalog.inner_items[positions]
        values = global_mean + model.bi[inner_items]
        if inner_user is not None:
            values = values + user_bias + model.qi[inner_items].dot(user_vector)
        scores[positions] = values
    lower, upper = model.trainset.rating_scale
    return np.clip(scores, lower, upper)

def svd_scores(model: SVD, user_id: int | str, movie_ids: Iterable[int]) -> np.ndarray:
    """Return a batch of Surprise-SVD estimates using its learned biased-MF terms.

    This is algebraically the estimate used by ``SVD.predict`` for known raw IDs,
    vectorized to make complete-catalog offline ranking feasible. Unknown IDs retain
    Surprise's global-mean fallback behavior.
    """
    return svd_catalog_scores(model, user_id, prepare_svd_catalog(model, movie_ids))

def cf_recommend(model: SVD, user_id: int | str, candidates: Iterable[int], k: int = 10) -> pd.DataFrame:
    movie_ids = np.asarray(list(candidates), dtype=int)
    scores = svd_scores(model, user_id, movie_ids)
    return pd.DataFrame({"movie_id": movie_ids, "score": scores}).nlargest(k, "score").reset_index(drop=True)

@dataclass(frozen=True)
class FoldInResult:
    """New-user parameters inferred against fixed, trained SVD item factors."""
    user_bias: float
    user_factors: np.ndarray
    known_ratings: int
    ignored_ratings: int
    minimum_ratings: int

    @property
    def ready(self) -> bool:
        return self.known_ratings >= self.minimum_ratings

    @property
    def confidence(self) -> str:
        if not self.ready:
            return "insufficient"
        if self.known_ratings < 10:
            return "limited"
        return "established"

def fold_in_user(model: SVD, ratings: pd.DataFrame, minimum_ratings: int = 5, regularization: float | None = None) -> FoldInResult:
    """Estimate a new user's bias and latent factors with regularized least squares.

    The trained item factors and item biases stay fixed. Ratings on movies unknown to
    the 1M SVD are counted but excluded from the algebra, never fabricated.
    """
    known_items, observed = [], []
    for row in ratings[["movie_id", "rating"]].itertuples(index=False):
        try:
            known_items.append(model.trainset.to_inner_iid(str(int(row.movie_id))))
            observed.append(float(row.rating))
        except (ValueError, TypeError):
            continue
    factors = np.zeros(model.qi.shape[1], dtype=float)
    if not known_items:
        return FoldInResult(0.0, factors, 0, len(ratings), minimum_ratings)
    items = np.asarray(known_items, dtype=int)
    values = np.asarray(observed, dtype=float) - float(model.trainset.global_mean) - model.bi[items]
    design = np.column_stack((np.ones(len(items)), model.qi[items]))
    bias_reg = float(regularization if regularization is not None else getattr(model, "reg_bu", .02))
    factor_reg = float(regularization if regularization is not None else getattr(model, "reg_pu", .02))
    penalty = np.diag(np.r_[bias_reg, np.full(model.qi.shape[1], factor_reg)])
    solution = np.linalg.solve(design.T @ design + penalty, design.T @ values)
    return FoldInResult(float(solution[0]), solution[1:], len(items), len(ratings) - len(items), minimum_ratings)

def fold_in_scores(model: SVD, fold_in: FoldInResult, candidates: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-5 estimates and an item-known mask for fixed-model fold-in."""
    catalog = prepare_svd_catalog(model, candidates)
    scores = np.full(len(catalog.movie_ids), np.nan, dtype=float)
    positions = np.flatnonzero(catalog.known_items)
    if len(positions):
        items = catalog.inner_items[positions]
        values = float(model.trainset.global_mean) + fold_in.user_bias + model.bi[items] + model.qi[items].dot(fold_in.user_factors)
        lower, upper = model.trainset.rating_scale
        scores[positions] = np.clip(values, lower, upper)
    return scores, catalog.known_items

def fold_in_recommend(model: SVD, ratings: pd.DataFrame, candidates: Iterable[int], k: int = 10, minimum_ratings: int = 5) -> tuple[pd.DataFrame, FoldInResult]:
    """Rank unseen known SVD items for a local profile, without model retraining."""
    fold_in = fold_in_user(model, ratings, minimum_ratings=minimum_ratings)
    candidate_ids = np.asarray(list(candidates), dtype=int)
    seen = set(ratings.movie_id.astype(int))
    candidate_ids = candidate_ids[~np.isin(candidate_ids, list(seen))]
    if not fold_in.ready:
        return pd.DataFrame(columns=["movie_id", "score", "predicted_rating"]), fold_in
    predictions, known = fold_in_scores(model, fold_in, candidate_ids)
    result = pd.DataFrame({"movie_id": candidate_ids[known], "score": predictions[known], "predicted_rating": predictions[known]})
    return result.nlargest(k, "score").reset_index(drop=True), fold_in

def local_hybrid_recommend(model: SVD, content: ContentRecommender, ratings: pd.DataFrame, candidates: Iterable[int], alpha: float = .8, k: int = 10, minimum_ratings: int = 5) -> tuple[pd.DataFrame, FoldInResult, str]:
    """Blend fold-in SVD and content; unknown SVD items keep explicit content fallback."""
    fold_in = fold_in_user(model, ratings, minimum_ratings=minimum_ratings)
    content_scores = content.score_all(ratings)
    if content_scores is None:
        return pd.DataFrame(columns=["movie_id", "score"]), fold_in, "content unavailable: no positive profile"
    catalog_ids = np.asarray(list(candidates), dtype=int)
    eligible = ~np.isin(catalog_ids, ratings.movie_id.astype(int).to_numpy())
    ids = catalog_ids[eligible]
    cb = np.asarray([content_scores[content.index_by_movie[movie_id]] for movie_id in ids])
    if not fold_in.ready:
        frame = pd.DataFrame({"movie_id": ids, "score": cb, "content_score": cb, "recommendation_source": "content fallback: insufficient fold-in ratings"})
        return frame.nlargest(k, "score").reset_index(drop=True), fold_in, "content fallback: insufficient ratings for SVD fold-in"
    predictions, known = fold_in_scores(model, fold_in, ids)
    cf = np.clip((predictions - 1) / 4, 0, 1)
    scores = np.where(known, alpha * cf + (1 - alpha) * np.clip(cb, 0, 1), np.clip(cb, 0, 1))
    source = np.where(known, "hybrid: SVD fold-in + content", "content fallback: movie unknown to SVD")
    frame = pd.DataFrame({"movie_id": ids, "score": scores, "predicted_rating": predictions, "cf_score": cf, "content_score": cb, "recommendation_source": source})
    return frame.nlargest(k, "score").reset_index(drop=True), fold_in, "hybrid: SVD fold-in + content"

def hybrid_recommend(model: SVD | None, content: ContentRecommender, history: pd.DataFrame, user_id: int | str, catalog: Iterable[int], alpha: float = .7, k: int = 10) -> tuple[pd.DataFrame, str]:
    """Use content-only for cold start; otherwise normalized CF + content score."""
    candidates = np.asarray([movie_id for movie_id in catalog if movie_id not in set(history.movie_id.astype(int))], dtype=int)
    content_all = content.score_all(history)
    if content_all is None or model is None:
        return content.recommend(history, k), "content (cold-start fallback)"
    content_scores = np.array([content_all[content.index_by_movie[movie_id]] for movie_id in candidates])
    cf = np.clip((svd_scores(model, user_id, candidates) - 1) / 4, 0, 1)
    score = alpha * cf + (1 - alpha) * np.clip(content_scores, 0, 1)
    return pd.DataFrame({"movie_id": candidates, "score": score, "cf_score": cf, "content_score": content_scores}).nlargest(k, "score").reset_index(drop=True), "hybrid"

