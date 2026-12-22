"""SQLite persistence for locally-created profiles, ratings, and watchlists."""
from __future__ import annotations
from pathlib import Path
import sqlite3
import pandas as pd

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS local_users (id INTEGER PRIMARY KEY AUTOINCREMENT, display_name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS local_ratings (user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, rating REAL NOT NULL CHECK(rating BETWEEN 1 AND 5), updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(user_id, movie_id), FOREIGN KEY(user_id) REFERENCES local_users(id));
CREATE TABLE IF NOT EXISTS watchlist (user_id INTEGER NOT NULL, movie_id INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(user_id, movie_id), FOREIGN KEY(user_id) REFERENCES local_users(id));
"""

def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

def initialize(path: Path) -> None:
    with connect(path) as connection: connection.executescript(SCHEMA)

def create_user(path: Path, display_name: str) -> int:
    with connect(path) as connection:
        cursor = connection.execute("INSERT INTO local_users(display_name) VALUES (?)", (display_name.strip(),))
        return int(cursor.lastrowid)

def list_users(path: Path) -> pd.DataFrame:
    """Return persisted profiles for UI selection without exposing raw SQL."""
    with connect(path) as connection:
        return pd.read_sql_query("SELECT id, display_name, created_at FROM local_users ORDER BY display_name COLLATE NOCASE", connection)

def upsert_rating(path: Path, user_id: int, movie_id: int, rating: float) -> None:
    with connect(path) as connection: connection.execute("INSERT INTO local_ratings(user_id,movie_id,rating) VALUES (?,?,?) ON CONFLICT(user_id,movie_id) DO UPDATE SET rating=excluded.rating, updated_at=CURRENT_TIMESTAMP", (user_id, movie_id, rating))

def user_ratings(path: Path, user_id: int) -> pd.DataFrame:
    with connect(path) as connection: return pd.read_sql_query("SELECT movie_id, rating FROM local_ratings WHERE user_id=? ORDER BY updated_at DESC", connection, params=(user_id,))

def add_watchlist(path: Path, user_id: int, movie_id: int) -> None:
    with connect(path) as connection: connection.execute("INSERT OR IGNORE INTO watchlist(user_id,movie_id) VALUES (?,?)", (user_id, movie_id))

def remove_watchlist(path: Path, user_id: int, movie_id: int) -> None:
    with connect(path) as connection: connection.execute("DELETE FROM watchlist WHERE user_id=? AND movie_id=?", (user_id, movie_id))

def watchlist_movies(path: Path, user_id: int) -> list[int]:
    with connect(path) as connection: return [row[0] for row in connection.execute("SELECT movie_id FROM watchlist WHERE user_id=? ORDER BY created_at DESC", (user_id,))]

