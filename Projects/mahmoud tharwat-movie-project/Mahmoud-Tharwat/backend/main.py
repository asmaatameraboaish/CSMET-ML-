from fastapi import FastAPI
from pydantic import BaseModel
from backend.recommender import (
    add_rating,
    evaluate_models,
    get_recommendations,
    get_similar_movies,
    load_data,
    recommend_by_genre,
)

app = FastAPI(title="Movie Recommender API")


class RatingInput(BaseModel):
    user_id: int
    movie_id: int
    rating: float


@app.get("/movies")
def list_movies():
    movies, _ = load_data()
    return movies[["movieId", "title", "genres"]].to_dict("records")


@app.get("/recommendations/{user_id}")
def recommendations(user_id: int, top_k: int = 5, mode: str = "hybrid"):
    return {
        "user_id": user_id,
        "mode": mode,
        "items": get_recommendations(user_id, top_k=top_k, mode=mode),
    }


@app.get("/similar/{movie_id}")
def similar_movies(movie_id: int, top_k: int = 5):
    return {"movie_id": movie_id, "items": get_similar_movies(movie_id, top_k=top_k)}


@app.get("/by-genre/{genre}")
def by_genre(genre: str, top_k: int = 5):
    return {"genre": genre, "items": recommend_by_genre(genre, top_k=top_k)}


@app.post("/ratings")
def submit_rating(payload: RatingInput):
    add_rating(payload.user_id, payload.movie_id, payload.rating)
    return {"status": "saved"}


@app.get("/metrics")
def metrics(k: int = 5):
    _, ratings = load_data()
    models = evaluate_models(ratings, k=k)
    hybrid = models["hybrid"]
    return {
        f"Precision@{k}": hybrid[f"Precision@{k}"],
        f"Recall@{k}": hybrid[f"Recall@{k}"],
        "models": models,
    }
