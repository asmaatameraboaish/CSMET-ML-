import pandas as pd

from src.catalog import catalog_stats, load_expanded_catalog, map_local_history_to_expanded, normalise_title, split_title_year
from src.models import ContentRecommender


def test_title_year_parsing_and_normalisation():
    assert split_title_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert split_title_year("No Year") == ("No Year", None)
    assert normalise_title("Amélie!") == "amelie"


def test_expanded_catalog_uses_unambiguous_title_year_mapping(tmp_path):
    raw = tmp_path
    pd.DataFrame({"movieId": [10, 11, 12], "title": ["Toy Story (1995)", "Modern Film (2022)", "Duplicate (2000)"], "genres": ["Adventure|Animation", "Drama", "Comedy"]}).to_csv(raw / "movies.csv", index=False)
    pd.DataFrame({"movieId": [10, 11, 12], "imdbId": [114709, 123, 456], "tmdbId": [862, 2, 3]}).to_csv(raw / "links.csv", index=False)
    ml1 = pd.DataFrame({"movie_id": [1, 2, 3], "title": ["Toy Story (1995)", "Duplicate (2000)", "Duplicate (2000)"], "genres": ["Adventure|Animation", "Comedy", "Comedy"]})
    catalog = load_expanded_catalog(raw, ml1)
    assert catalog.loc[catalog.ml32m_movie_id == 10, "ml1m_movie_id"].iloc[0] == 1
    assert catalog.loc[catalog.ml32m_movie_id == 12, "ml1m_movie_id"].isna().iloc[0]
    stats = catalog_stats(catalog)
    assert stats["movies_after_2010"] == 1
    history = map_local_history_to_expanded(pd.DataFrame({"movie_id": [1, 99], "rating": [5., 4.]}), catalog)
    assert history.movie_id.tolist() == ["ml32m:10"]
    content = ContentRecommender(catalog.rename(columns={"catalog_movie_id": "movie_id"})[["movie_id", "title", "genres"]])
    assert content.similar_movies("ml32m:10", 1).iloc[0].movie_id in {"ml32m:11", "ml32m:12"}
