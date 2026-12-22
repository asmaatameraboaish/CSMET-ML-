"""Explicit strategy dispatch for CineMatch recommendation pages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import pandas as pd
from .models import (
    ContentRecommender, PopularityModel, cf_recommend, fold_in_recommend,
    hybrid_recommend, local_hybrid_recommend,
)

if TYPE_CHECKING:
    from surprise import SVD

STRATEGIES = {
    "Automatic Recommendation": "Chooses hybrid for users with collaborative information and content fallback for limited local profiles.",
    "Collaborative Filtering (SVD)": "Ranks movies with a trained SVD user factor, or a regularized SVD fold-in for eligible local profiles.",
    "Content-Based Filtering": "Matches a centered rating-weighted TF-IDF genre profile with cosine similarity.",
    "Hybrid Recommendation": "Combines normalized collaborative and content scores using the validation-selected weight.",
    "Popularity-Based Recommendation": "Ranks unseen movies using a Bayesian-adjusted rating baseline from training data.",
}

@dataclass
class RecommendationResponse:
    frame: pd.DataFrame
    selected_strategy: str
    effective_strategy: str
    user_kind: str
    detail: str
    fold_in_known_ratings: int | None = None
    fold_in_confidence: str | None = None

def recommend_for_profile(
    strategy: str, user_kind: str, user_id: int, history: pd.DataFrame,
    catalog: Iterable[int], model: SVD, content: ContentRecommender,
    popularity: PopularityModel, alpha: float, k: int, minimum_fold_in_ratings: int = 5,
) -> RecommendationResponse:
    """Honor the caller's choice and document every fallback rather than hiding it."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported recommendation strategy: {strategy}")
    candidate_ids = list(catalog)
    automatic = strategy == "Automatic Recommendation"
    chosen = strategy
    if automatic:
        chosen = "Hybrid Recommendation" if user_kind == "demo" else "Hybrid Recommendation"
    if chosen == "Popularity-Based Recommendation":
        return RecommendationResponse(popularity.recommend(history.movie_id, k), strategy, "Popularity baseline", user_kind, "Uses training-set Bayesian-adjusted popularity; rated movies are excluded.")
    if chosen == "Content-Based Filtering":
        return RecommendationResponse(content.recommend(history, k), strategy, "Content-based TF-IDF", user_kind, "Uses your rating-weighted genre profile; rated movies are excluded.")
    if user_kind == "demo":
        if chosen == "Collaborative Filtering (SVD)":
            candidates = [movie_id for movie_id in candidate_ids if movie_id not in set(history.movie_id.astype(int))]
            return RecommendationResponse(cf_recommend(model, user_id, candidates, k), strategy, "Trained SVD user factor", user_kind, "Uses the stored MovieLens 1M SVD user factor.")
        frame, method = hybrid_recommend(model, content, history, user_id, candidate_ids, alpha, k)
        return RecommendationResponse(frame, strategy, "Hybrid: trained SVD + content", user_kind, f"{method}; alpha={alpha:.1f} selected on validation.")
    if chosen == "Collaborative Filtering (SVD)":
        frame, fold_in = fold_in_recommend(model, history, candidate_ids, k, minimum_fold_in_ratings)
        if fold_in.ready:
            return RecommendationResponse(frame, strategy, "SVD fold-in for new user", user_kind, f"Estimated from {fold_in.known_ratings} known-item ratings; confidence: {fold_in.confidence}.", fold_in.known_ratings, fold_in.confidence)
        fallback = content.recommend(history, k)
        return RecommendationResponse(fallback, strategy, "Content fallback", user_kind, f"SVD fold-in requires {minimum_fold_in_ratings} known SVD ratings; only {fold_in.known_ratings} were usable.", fold_in.known_ratings, fold_in.confidence)
    frame, fold_in, detail = local_hybrid_recommend(model, content, history, candidate_ids, alpha, k, minimum_fold_in_ratings)
    effective = "Hybrid: SVD fold-in + content" if fold_in.ready else "Content fallback"
    return RecommendationResponse(frame, strategy, effective, user_kind, detail, fold_in.known_ratings, fold_in.confidence)
