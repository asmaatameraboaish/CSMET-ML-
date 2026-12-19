from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    movies = pd.DataFrame(
        [
            (1, "Dune: Part Two (2024)", "Sci-Fi|Adventure|Drama"),
            (2, "Inception (2010)", "Action|Sci-Fi|Thriller"),
            (3, "Interstellar (2014)", "Adventure|Drama|Sci-Fi"),
            (4, "The Dark Knight (2008)", "Action|Crime|Drama"),
            (5, "Parasite (2019)", "Comedy|Drama|Thriller"),
            (6, "Mad Max: Fury Road (2015)", "Action|Adventure|Sci-Fi"),
            (7, "Arrival (2016)", "Drama|Mystery|Sci-Fi"),
            (8, "Whiplash (2014)", "Drama|Music"),
            (9, "Blade Runner 2049 (2017)", "Mystery|Sci-Fi|Thriller"),
            (10, "Toy Story (1995)", "Adventure|Animation|Comedy"),
        ],
        columns=["movieId", "title", "genres"],
    )
    movies.to_csv(data_dir / "movies.csv", index=False)

    rng = np.random.default_rng(42)
    rows = []
    for user_id in range(1, 31):
        picked = rng.choice(movies["movieId"].to_numpy(), size=6, replace=False)
        for movie_id in picked:
            rating = float(rng.choice([2.5, 3.5, 4.0, 4.5, 5.0]))
            rows.append((user_id, int(movie_id), rating))

    pd.DataFrame(rows, columns=["userId", "movieId", "rating"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    print("تم إنشاء ملفات movies.csv و ratings.csv داخل data/")


if __name__ == "__main__":
    main()
