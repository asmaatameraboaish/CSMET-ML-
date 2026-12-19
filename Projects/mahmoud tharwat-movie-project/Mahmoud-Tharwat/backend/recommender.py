from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")


def load_data():
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    movies["genres_clean"] = movies["genres"].fillna("").str.replace("|", " ", regex=False)
    return movies, ratings


def add_rating(user_id: int, movie_id: int, rating: float):
    ratings_path = DATA_DIR / "ratings.csv"
    ratings = pd.read_csv(ratings_path)
    mask = (ratings["userId"] == user_id) & (ratings["movieId"] == movie_id)
    if mask.any():
        ratings.loc[mask, "rating"] = rating
    else:
        ratings = pd.concat(
            [ratings, pd.DataFrame([{"userId": user_id, "movieId": movie_id, "rating": rating}])],
            ignore_index=True,
        )
    ratings.to_csv(ratings_path, index=False)


def _build_content_index(movies: pd.DataFrame):
    vec = TfidfVectorizer()
    tfidf = vec.fit_transform(movies["genres_clean"])
    movie_ids = movies["movieId"].astype(int).to_numpy()
    id_to_pos = {int(mid): i for i, mid in enumerate(movie_ids)}
    return tfidf, movie_ids, id_to_pos


def _compute_content_scores_fast(
    tfidf,
    movie_ids: np.ndarray,
    id_to_pos: dict[int, int],
    user_ratings: pd.DataFrame,
) -> dict[int, float]:
    if user_ratings.empty:
        return {}

    valid_rows = [
        (id_to_pos[int(r["movieId"])], float(r["rating"]) - 2.5)
        for _, r in user_ratings.iterrows()
        if int(r["movieId"]) in id_to_pos
    ]
    if not valid_rows:
        return {}

    positions = [p for p, _ in valid_rows]
    weights = np.array([w for _, w in valid_rows], dtype=float)
    sim_sub = cosine_similarity(tfidf[positions], tfidf)
    scores = weights @ sim_sub
    return {int(mid): float(scores[i]) for i, mid in enumerate(movie_ids)}


def _compute_svd_predictions(ratings: pd.DataFrame, n_components: int = 12):
    top_movies = ratings["movieId"].value_counts().head(1500).index
    filtered = ratings[ratings["movieId"].isin(top_movies)]
    pivot = filtered.pivot(index="userId", columns="movieId", values="rating").fillna(0.0)
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return None
    n_comp = min(n_components, pivot.shape[1] - 1, pivot.shape[0] - 1)
    svd = TruncatedSVD(n_components=max(1, n_comp), random_state=42)
    user_vecs = svd.fit_transform(pivot.values)
    preds = user_vecs @ svd.components_
    return pd.DataFrame(preds, index=pivot.index, columns=pivot.columns)


def evaluate_models(ratings: pd.DataFrame, k: int = 5, threshold: float = 4.0):
    if ratings["userId"].nunique() < 2 or ratings.shape[0] < 10:
        return {
            "collaborative": {f"Precision@{k}": 0.0, f"Recall@{k}": 0.0},
            "content": {f"Precision@{k}": 0.0, f"Recall@{k}": 0.0},
            "hybrid": {f"Precision@{k}": 0.0, f"Recall@{k}": 0.0},
        }

    movies, _ = load_data()
    tfidf, movie_ids, id_to_pos = _build_content_index(movies)

    test_df = ratings.groupby("userId").sample(frac=0.2, random_state=42)
    train_df = ratings.drop(test_df.index)

    pred_df = _compute_svd_predictions(train_df)
    relevant_by_user = (
        test_df[test_df["rating"] >= threshold]
        .groupby("userId")["movieId"]
        .apply(set)
    )
    seen_by_user = train_df.groupby("userId")["movieId"].apply(set)

    eval_users = list(relevant_by_user.keys())[:100]
    stats = {
        "collaborative": {"p": [], "r": []},
        "content": {"p": [], "r": []},
        "hybrid": {"p": [], "r": []},
    }

    for uid in eval_users:
        rel_items = relevant_by_user.get(uid, set())
        if not rel_items:
            continue
        seen = seen_by_user.get(uid, set())
        user_train = train_df[train_df["userId"] == uid]
        cb_map = _compute_content_scores_fast(tfidf, movie_ids, id_to_pos, user_train)

        cf_map = {}
        if pred_df is not None and uid in pred_df.index:
            cf_map = pred_df.loc[uid].to_dict()

        candidate_ids = [int(mid) for mid in movie_ids if int(mid) not in seen]
        if not candidate_ids:
            continue

        cf_ranked = sorted(candidate_ids, key=lambda m: cf_map.get(m, 0.0), reverse=True)[:k]
        cb_ranked = sorted(candidate_ids, key=lambda m: cb_map.get(m, 0.0), reverse=True)[:k]
        hy_ranked = sorted(
            candidate_ids,
            key=lambda m: 0.5 * cb_map.get(m, 0.0) + 0.5 * cf_map.get(m, 0.0),
            reverse=True,
        )[:k]

        for name, ranked in [("collaborative", cf_ranked), ("content", cb_ranked), ("hybrid", hy_ranked)]:
            hits = len(set(ranked) & rel_items)
            stats[name]["p"].append(hits / k)
            stats[name]["r"].append(hits / len(rel_items))

    return {
        name: {
            f"Precision@{k}": round(float(np.mean(vals["p"])), 3) if vals["p"] else 0.0,
            f"Recall@{k}": round(float(np.mean(vals["r"])), 3) if vals["r"] else 0.0,
        }
        for name, vals in stats.items()
    }


def get_recommendations(user_id: int, top_k: int = 5, mode: str = "hybrid"):
    movies, ratings = load_data()
    tfidf, movie_ids, id_to_pos = _build_content_index(movies)

    user_ratings = ratings[ratings["userId"] == user_id]
    liked_ids = [
        int(r["movieId"])
        for _, r in user_ratings[user_ratings["rating"] >= 4.0].iterrows()
        if int(r["movieId"]) in id_to_pos
    ]
    title_map = dict(zip(movies["movieId"].astype(int), movies["title"]))
    genre_map = dict(zip(movies["movieId"].astype(int), movies["genres"]))
    liked_titles = [title_map[mid] for mid in liked_ids]

    cb_map = _compute_content_scores_fast(tfidf, movie_ids, id_to_pos, user_ratings)
    pred_df = _compute_svd_predictions(ratings)
    cf_map = {}
    if pred_df is not None and user_id in pred_df.index:
        cf_map = pred_df.loc[user_id].to_dict()

    seen_ids = set(user_ratings["movieId"].astype(int))
    results = []

    for mid in movie_ids:
        mid = int(mid)
        if mid in seen_ids:
            continue

        cb_val = cb_map.get(mid, 0.0)
        cf_val = float(cf_map.get(mid, 0.0))

        if mode == "content":
            score = cb_val
            reason = (
                f"يشبه ما أعجبك مثل: {liked_titles[0]}"
                if liked_titles
                else f"مناسب حسب النوع: {genre_map.get(mid, '')}"
            )
        elif mode == "collaborative":
            score = cf_val
            reason = "مقترح بناءً على تقييمات مستخدمين ذوي ذوق قريب منك"
        else:
            score = 0.5 * cb_val + 0.5 * cf_val
            reason = (
                f"يشبه ما أعجبك مثل: {liked_titles[0]}"
                if liked_titles
                else f"مناسب حسب النوع: {genre_map.get(mid, '')}"
            )

        results.append(
            {
                "movieId": mid,
                "title": title_map.get(mid, ""),
                "genres": genre_map.get(mid, ""),
                "score": round(float(score), 3),
                "reason": reason,
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def get_similar_movies(movie_id: int, top_k: int = 5):
    movies, _ = load_data()
    tfidf, movie_ids, id_to_pos = _build_content_index(movies)
    if movie_id not in id_to_pos:
        return []

    target_pos = id_to_pos[movie_id]
    sims = cosine_similarity(tfidf[target_pos], tfidf).flatten()
    target_title = movies.iloc[target_pos]["title"]

    ranked_positions = np.argsort(sims)[::-1]
    results = []
    for pos in ranked_positions:
        mid = int(movie_ids[pos])
        if mid == movie_id:
            continue
        row = movies.iloc[pos]
        results.append(
            {
                "movieId": mid,
                "title": row["title"],
                "genres": row["genres"],
                "score": round(float(sims[pos]), 3),
                "reason": f"مشابه في النوع والمحتوى لفيلم: {target_title}",
            }
        )
        if len(results) >= top_k:
            break
    return results


def recommend_by_genre(genre: str, top_k: int = 5):
    movies, ratings = load_data()
    matched = movies[movies["genres"].str.contains(genre, case=False, na=False)].copy()
    if matched.empty:
        return []

    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
    merged = matched.merge(stats, on="movieId", how="left").fillna({"mean": 0.0, "count": 0})
    merged["rank_score"] = merged["mean"] * np.log1p(merged["count"])
    top = merged.sort_values("rank_score", ascending=False).head(top_k)

    return [
        {
            "movieId": int(r["movieId"]),
            "title": r["title"],
            "genres": r["genres"],
            "score": round(float(r["mean"]), 2),
            "reason": f"من أعلى أفلام {genre} تقييمًا ({int(r['count'])} تقييم)",
        }
        for _, r in top.iterrows()
    ]
