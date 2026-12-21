import pandas as pd
from src.preprocessing import chronological_split, parse_genres

def test_parse_genres_preserves_compound_labels():
    assert parse_genres("Film-Noir|Sci-Fi|Action") == ["Film-Noir", "Sci-Fi", "Action"]

def test_chronological_split_keeps_latest_in_test():
    ratings = pd.DataFrame({"user_id": [1] * 10, "movie_id": range(10), "rating": [4.] * 10, "timestamp": range(10)})
    train, validation, test = chronological_split(ratings)
    assert len(train) == 7 and len(validation) == 1 and len(test) == 2
    assert train.timestamp.max() < validation.timestamp.min() < test.timestamp.min()

