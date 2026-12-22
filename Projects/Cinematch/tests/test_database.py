from src.database import add_watchlist, create_user, initialize, list_users, remove_watchlist, upsert_rating, user_ratings, watchlist_movies

def test_rating_upsert_and_watchlist(tmp_path):
    db = tmp_path / "test.sqlite3"; initialize(db)
    user_id = create_user(db, "Ava")
    assert list_users(db).iloc[0].display_name == "Ava"
    upsert_rating(db, user_id, 12, 4.0); upsert_rating(db, user_id, 12, 5.0)
    assert user_ratings(db, user_id).iloc[0].rating == 5.0
    add_watchlist(db, user_id, 12); assert watchlist_movies(db, user_id) == [12]
    remove_watchlist(db, user_id, 12); assert watchlist_movies(db, user_id) == []

