import pandas as pd

from src.metrics import evaluate_ranker, ranking_metrics
from src.models import ContentRecommender, PopularityModel, fit_svd, hybrid_recommend


def test_ranking_metrics_use_per_user_relevance_and_cutoff():
    recommendations = {1: [2, 3], 2: [1, 3]}
    test = pd.DataFrame({"user_id": [1, 1, 2], "movie_id": [2, 4, 3], "rating": [5., 2., 4.]})
    metrics = ranking_metrics(recommendations, test, k=2)
    assert metrics["evaluated_users"] == 2
    assert metrics["precision_at_10"] == 0.5
    assert metrics["recall_at_10"] == 1.0


def test_hybrid_excludes_history_and_exposes_normalized_components():
    movies = pd.DataFrame({"movie_id": [1, 2, 3, 4], "title": ["A", "B", "C", "D"], "genres": ["Action", "Action|Sci-Fi", "Romance", "Sci-Fi"]})
    ratings = pd.DataFrame({"user_id": [1, 1, 2, 2, 3, 3], "movie_id": [1, 3, 1, 2, 2, 4], "rating": [5., 1., 4., 5., 3., 4.]})
    content = ContentRecommender(movies)
    model = fit_svd(ratings, {"n_factors": 2, "n_epochs": 2, "random_state": 42})
    history = ratings[ratings.user_id == 1]
    ranked, method = hybrid_recommend(model, content, history, 1, movies.movie_id, alpha=.8, k=2)
    assert method == "hybrid"
    assert not set(ranked.movie_id).intersection({1, 3})
    assert ranked.cf_score.between(0, 1).all()
    assert ranked.content_score.between(0, 1).all()


def test_content_evaluation_excludes_known_movies():
    movies = pd.DataFrame({"movie_id": [1, 2, 3], "title": ["A", "B", "C"], "genres": ["Sci-Fi", "Sci-Fi", "Romance"]})
    train = pd.DataFrame({"user_id": [1], "movie_id": [1], "rating": [5.]})
    test = pd.DataFrame({"user_id": [1], "movie_id": [2], "rating": [5.]})
    content = ContentRecommender(movies)
    metrics = evaluate_ranker("content", train, test, movies.movie_id.tolist(), PopularityModel.fit(train), content)
    assert metrics["evaluated_users"] == 1
    assert metrics["recall_at_10"] == 1.0

