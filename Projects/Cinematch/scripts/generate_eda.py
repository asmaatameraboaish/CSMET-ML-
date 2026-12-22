"""Create reproducible EDA statistics and plots from validated MovieLens 1M data."""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARTIFACTS, DATA_RAW, ensure_directories
from src.data import load_raw_data, validate_and_clean
from src.preprocessing import build_eda, parse_genres

def save_plot(plotter, filename: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    plotter(axis)
    figure.tight_layout()
    figure.savefig(ARTIFACTS / filename, dpi=150)
    plt.close(figure)

def histogram(values, title: str, xlabel: str, ylabel: str, color: str):
    def draw(axis):
        axis.hist(values, bins=50, color=color)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return draw

def genre_bar(counts: Counter):
    def draw(axis):
        axis.bar(list(counts.keys()), list(counts.values()), color="#7657A8")
        axis.tick_params(axis="x", rotation=65)
        axis.set(title="Movie genre counts", xlabel="Genre", ylabel="Movies")
    return draw

def count_vs_mean(stats):
    def draw(axis):
        axis.scatter(stats.rating_count, stats.mean_rating, alpha=.25, s=8, color="#275D8C")
        axis.set(title="Rating count versus mean rating", xlabel="Rating count", ylabel="Mean rating")
        axis.set_xscale("log")
    return draw

def main() -> None:
    ensure_directories()
    ratings, movies, users, quality = validate_and_clean(*load_raw_data(DATA_RAW))
    movie_stats = ratings.groupby("movie_id").rating.agg(rating_count="size", mean_rating="mean")
    user_counts = ratings.groupby("user_id").size()
    genre_counts = Counter(genre for genres in movies.genres for genre in parse_genres(genres))
    minimum_count = 50
    highest = movie_stats[movie_stats.rating_count >= minimum_count].sort_values("mean_rating", ascending=False).head(20).reset_index().merge(movies[["movie_id", "title"]], on="movie_id")
    most_rated = movie_stats.sort_values("rating_count", ascending=False).head(20).reset_index().merge(movies[["movie_id", "title"]], on="movie_id")
    summary = {
        **build_eda(ratings, movies), "quality": quality.__dict__, "rating_distribution": {str(key): int(value) for key, value in ratings.rating.value_counts().sort_index().items()},
        "top_rated_minimum_count": minimum_count, "most_rated_movies": most_rated[["title", "rating_count", "mean_rating"]].to_dict(orient="records"),
        "highest_rated_movies": highest[["title", "rating_count", "mean_rating"]].to_dict(orient="records"),
        "genre_distribution": dict(sorted(genre_counts.items(), key=lambda item: item[1], reverse=True)),
    }
    (ARTIFACTS / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_plot(lambda ax: ratings.rating.value_counts().sort_index().plot.bar(ax=ax, color="#275D8C", title="MovieLens 1M rating distribution", xlabel="Rating", ylabel="Ratings"), "eda_rating_distribution.png")
    save_plot(histogram(user_counts, "Ratings per user", "Ratings", "Users", "#3E8E7E"), "eda_user_activity.png")
    save_plot(histogram(movie_stats.rating_count, "Ratings per movie", "Ratings", "Movies", "#C67B3C"), "eda_movie_activity.png")
    save_plot(genre_bar(genre_counts), "eda_genre_distribution.png")
    save_plot(count_vs_mean(movie_stats), "eda_rating_count_vs_mean.png")
    print(json.dumps({"summary": str(ARTIFACTS / "eda_summary.json"), "charts": 5, "ratings": len(ratings)}, indent=2))

if __name__ == "__main__":
    main()

