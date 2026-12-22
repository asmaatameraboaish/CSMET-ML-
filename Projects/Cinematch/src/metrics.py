"""Evaluation utilities. Ranking relevance is held-out rating >= 4."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .models import ContentRecommender, PopularityModel, cf_recommend, hybrid_recommend, prepare_svd_catalog, svd_catalog_scores

def ranking_metrics(recommendations: dict[int, list[int]], test: pd.DataFrame, k: int = 10) -> dict:
    relevant = test[test.rating >= 4].groupby("user_id").movie_id.apply(set).to_dict()
    precisions, recalls, ndcgs = [], [], []
    for user_id, actual in relevant.items():
        if not actual or user_id not in recommendations:
            continue
        predicted = recommendations[user_id][:k]
        hits = [movie_id in actual for movie_id in predicted]
        precisions.append(sum(hits) / k)
        recalls.append(sum(hits) / len(actual))
        dcg = sum(hit / math.log2(position + 2) for position, hit in enumerate(hits))
        ideal = sum(1 / math.log2(position + 2) for position in range(min(k, len(actual))))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    return {"precision_at_10": float(np.mean(precisions)) if precisions else 0., "recall_at_10": float(np.mean(recalls)) if recalls else 0., "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else 0., "evaluated_users": len(precisions)}

def rating_metrics(model, test: pd.DataFrame) -> dict:
    """Compute real SVD held-out errors in batches using trained factors/biases."""
    predictions = np.empty(len(test), dtype=float)
    for user_id, positions in test.groupby("user_id").indices.items():
        subset = test.iloc[positions]
        prepared = prepare_svd_catalog(model, subset.movie_id.astype(int))
        predictions[positions] = svd_catalog_scores(model, user_id, prepared)
    errors = predictions - test.rating.to_numpy(dtype=float)
    return {"rmse": float(np.sqrt(np.mean(errors ** 2))), "mae": float(np.mean(np.abs(errors)))}

def _top_k(movie_ids: np.ndarray, scores: np.ndarray, k: int) -> list[int]:
    if len(movie_ids) == 0:
        return []
    count = min(k, len(movie_ids))
    # Stable movie-ID tie breaking prevents equal fallback scores from changing
    # metrics across NumPy versions or runs.
    positions = np.lexsort((movie_ids, -scores))[:count]
    return movie_ids[positions].astype(int).tolist()

def evaluate_ranker(method: str, train_history: pd.DataFrame, test: pd.DataFrame, catalog: list[int], popularity: PopularityModel, content: ContentRecommender, model=None, alpha: float=.7, max_users: int | None=None) -> dict:
    users = list(test[test.rating >= 4].user_id.drop_duplicates())
    if max_users:
        users = users[:max_users]
    recommendations = {}
    histories = {int(user_id): group for user_id, group in train_history.groupby("user_id", sort=False)}
    catalog_array = np.asarray(catalog, dtype=int)
    prepared_catalog = prepare_svd_catalog(model, catalog_array) if method in {"cf", "hybrid"} else None
    for user_id in users:
        history = histories.get(int(user_id), train_history.iloc[0:0])
        if method == "popularity": result = popularity.recommend(history.movie_id, 10)
        elif method == "content": result = content.recommend(history, 10)
        elif method == "cf":
            eligible = ~np.isin(catalog_array, history.movie_id.astype(int).to_numpy())
            recommendations[int(user_id)] = _top_k(catalog_array[eligible], svd_catalog_scores(model, user_id, prepared_catalog)[eligible], 10)
            continue
        elif method == "hybrid":
            eligible = ~np.isin(catalog_array, history.movie_id.astype(int).to_numpy())
            content_all = content.score_all(history)
            if content_all is None:
                recommendations[int(user_id)] = []
                continue
            cf = np.clip((svd_catalog_scores(model, user_id, prepared_catalog)[eligible] - 1) / 4, 0, 1)
            cb = np.clip(content_all, 0, 1)[eligible]
            recommendations[int(user_id)] = _top_k(catalog_array[eligible], alpha * cf + (1 - alpha) * cb, 10)
            continue
        recommendations[int(user_id)] = result.movie_id.astype(int).tolist()
    metrics = ranking_metrics(recommendations, test[test.user_id.isin(users)])
    recommended_set = {movie for movies in recommendations.values() for movie in movies}
    metrics["catalog_coverage"] = len(recommended_set) / max(1, len(catalog))
    return metrics

def evaluate_hybrid_weights(train_history: pd.DataFrame, test: pd.DataFrame, catalog: list[int], content: ContentRecommender, model, alphas: tuple[float, ...], k: int = 10, max_users: int | None = None) -> dict[str, dict]:
    """Evaluate every alpha from one CF/content vector calculation per user."""
    users = list(test[test.rating >= 4].user_id.drop_duplicates())
    if max_users: users = users[:max_users]
    catalog_array = np.asarray(catalog, dtype=int)
    prepared_catalog = prepare_svd_catalog(model, catalog_array)
    histories = {int(user_id): group for user_id, group in train_history.groupby("user_id", sort=False)}
    recommendations = {alpha: {} for alpha in alphas}
    for user_id in users:
        history = histories.get(int(user_id), train_history.iloc[0:0])
        candidates = catalog_array[~np.isin(catalog_array, history.movie_id.astype(int).to_numpy())]
        content_all = content.score_all(history)
        if content_all is None:
            for alpha in alphas: recommendations[alpha][int(user_id)] = []
            continue
        content_scores = np.asarray([content_all[content.index_by_movie[int(movie_id)]] for movie_id in candidates])
        cf_scores = np.clip((svd_catalog_scores(model, user_id, prepared_catalog)[~np.isin(catalog_array, history.movie_id.astype(int).to_numpy())] - 1) / 4, 0, 1)
        for alpha in alphas:
            scores = alpha * cf_scores + (1 - alpha) * np.clip(content_scores, 0, 1)
            recommendations[alpha][int(user_id)] = _top_k(candidates, scores, k)
    output = {}
    scoped_test = test[test.user_id.isin(users)]
    for alpha, by_user in recommendations.items():
        metric = ranking_metrics(by_user, scoped_test, k)
        metric["catalog_coverage"] = len({movie for movies in by_user.values() for movie in movies}) / max(1, len(catalog))
        output[str(alpha)] = metric
    return output

