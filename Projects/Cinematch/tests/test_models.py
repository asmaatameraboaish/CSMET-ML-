import pandas as pd
import pytest
from src.models import ContentRecommender, PopularityModel, fit_svd, prepare_svd_catalog, svd_catalog_scores, svd_scores

def test_content_excludes_rated_movies_and_finds_genre_match():
    movies = pd.DataFrame({"movie_id": [1, 2, 3], "title": ["Space", "More Space", "Romance"], "genres": ["Sci-Fi|Action", "Sci-Fi", "Romance"]})
    ratings = pd.DataFrame({"movie_id": [1], "rating": [5.0]})
    recommendations = ContentRecommender(movies).recommend(ratings, 2)
    assert 1 not in recommendations.movie_id.tolist()
    assert recommendations.iloc[0].movie_id == 2

def test_popularity_excludes_seen_movies():
    ratings = pd.DataFrame({"movie_id": [1, 1, 2, 2], "rating": [5., 4., 3., 3.]})
    assert PopularityModel.fit(ratings).recommend([1], 1).iloc[0].movie_id == 2

def test_vectorized_svd_score_matches_surprise_prediction():
    ratings = pd.DataFrame({"user_id": [1, 1, 2, 2], "movie_id": [1, 2, 1, 2], "rating": [5., 3., 4., 2.]})
    model = fit_svd(ratings, {"n_factors": 2, "n_epochs": 2, "random_state": 42})
    assert svd_scores(model, 1, [2])[0] == pytest.approx(model.predict("1", "2").est)
    prepared = prepare_svd_catalog(model, [1, 2])
    assert svd_catalog_scores(model, 1, prepared)[1] == pytest.approx(model.predict("1", "2").est)
    assert svd_catalog_scores(model, 1, prepare_svd_catalog(model, [999]))[0] == pytest.approx(model.predict("1", "999").est)

