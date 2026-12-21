import numpy as np
import pandas as pd

from src.models import ContentRecommender, PopularityModel, fit_svd, fold_in_recommend, fold_in_scores, fold_in_user, local_hybrid_recommend
from src.recommendations import STRATEGIES, recommend_for_profile


def trained_fixture():
    movies = pd.DataFrame({"movie_id": [1, 2, 3, 4, 5, 6], "title": list("ABCDEF"), "genres": ["Action", "Sci-Fi", "Action|Sci-Fi", "Drama", "Comedy", "Sci-Fi"]})
    ratings = pd.DataFrame({"user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3], "movie_id": [1, 2, 3, 1, 4, 5, 2, 5, 6], "rating": [5., 4., 5., 4., 2., 3., 4., 5., 4.]})
    return movies, ratings, fit_svd(ratings, {"n_factors": 3, "n_epochs": 5, "random_state": 42})


def test_fold_in_requires_minimum_known_ratings_and_ignores_unknowns():
    _, _, model = trained_fixture()
    short_history = pd.DataFrame({"movie_id": [1, 999], "rating": [5., 4.]})
    fold_in = fold_in_user(model, short_history, minimum_ratings=3)
    assert fold_in.known_ratings == 1 and fold_in.ignored_ratings == 1 and not fold_in.ready
    frame, returned = fold_in_recommend(model, short_history, [1, 2, 3], minimum_ratings=3)
    assert frame.empty and returned.known_ratings == fold_in.known_ratings and returned.ignored_ratings == fold_in.ignored_ratings


def test_fold_in_predictions_are_finite_and_exclude_rated_movies():
    movies, ratings, model = trained_fixture()
    history = pd.DataFrame({"movie_id": [1, 2, 3, 4, 5], "rating": [5., 4., 5., 2., 3.]})
    fold_in = fold_in_user(model, history, minimum_ratings=5)
    scores, known = fold_in_scores(model, fold_in, [1, 2, 3, 4, 5, 6, 999])
    assert fold_in.ready and np.isfinite(scores[known]).all() and np.isnan(scores[-1])
    frame, _ = fold_in_recommend(model, history, movies.movie_id, minimum_ratings=5)
    assert not set(frame.movie_id).intersection(set(history.movie_id))


def test_strategy_selection_respects_demo_and_local_fallbacks():
    movies, ratings, model = trained_fixture()
    content = ContentRecommender(movies)
    popularity = PopularityModel.fit(ratings)
    demo_history = ratings[ratings.user_id == 1]
    response = recommend_for_profile("Collaborative Filtering (SVD)", "demo", 1, demo_history, movies.movie_id, model, content, popularity, .8, 3)
    assert response.effective_strategy == "Trained SVD user factor"
    local_history = pd.DataFrame({"movie_id": [1], "rating": [5.]})
    local = recommend_for_profile("Collaborative Filtering (SVD)", "local", -1, local_history, movies.movie_id, model, content, popularity, .8, 3)
    assert local.effective_strategy == "Content fallback"
    assert set(STRATEGIES).issuperset({"Automatic Recommendation", "Hybrid Recommendation"})


def test_local_hybrid_uses_fold_in_when_eligible():
    movies, ratings, model = trained_fixture()
    history = pd.DataFrame({"movie_id": [1, 2, 3, 4, 5], "rating": [5., 4., 5., 2., 3.]})
    frame, fold_in, method = local_hybrid_recommend(model, ContentRecommender(movies), history, movies.movie_id, .8, 3, 5)
    assert fold_in.ready and method.startswith("hybrid")
    assert frame.recommendation_source.str.contains("hybrid").all()
