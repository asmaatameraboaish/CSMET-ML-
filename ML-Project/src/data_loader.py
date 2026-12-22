from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TEXT_CANDIDATES = ("review", "text", "content", "comment", "review_text")
LABEL_CANDIDATES = ("sentiment", "label", "target", "class", "polarity")

def _canonical(name: object) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())

def _find_column(columns, candidates):
    normalized = {_canonical(c): c for c in columns}
    for candidate in candidates:
        if _canonical(candidate) in normalized:
            return normalized[_canonical(candidate)]
    return None

def discover_dataset(data_dir: Path = DATA_DIR) -> Path:
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".parquet", ".json", ".jsonl"}) if data_dir.exists() else []
    # The supplied project brief's dataset may already be at the workspace root.
    if not files and data_dir == DATA_DIR:
        files = sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".parquet", ".json", ".jsonl"})
    if not files:
        raise FileNotFoundError(f"No CSV, Parquet, or JSON dataset found under {data_dir}. Place your IMDb dataset in the data/ folder.")
    # Prefer a dataset with recognizable text and sentiment columns.
    for path in files:
        try:
            frame = read_frame(path, nrows=5)
            if _find_column(frame.columns, TEXT_CANDIDATES) and _find_column(frame.columns, LABEL_CANDIDATES):
                return path
        except Exception:
            continue
    return files[0]

def read_frame(path: Path, nrows: int | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=nrows, encoding="utf-8", on_bad_lines="skip")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported dataset format: {suffix}")

def load_dataset(data_dir: Path = DATA_DIR, full: bool = True):
    path = discover_dataset(data_dir)
    frame = read_frame(path, None if full else 500)
    text_col = _find_column(frame.columns, TEXT_CANDIDATES)
    label_col = _find_column(frame.columns, LABEL_CANDIDATES)
    if text_col is None or label_col is None:
        raise ValueError(f"Could not identify review and sentiment columns in {path.name}. Columns found: {list(frame.columns)}")
    result = frame[[text_col, label_col]].rename(columns={text_col: "review", label_col: "sentiment"}).copy()
    result["review"] = result["review"].fillna("").astype(str)
    result["sentiment"] = result["sentiment"].astype("string").str.strip().str.lower()
    result = result[result.review.str.strip().ne("") & result.sentiment.notna()]
    labels = result.sentiment.map({"positive": "positive", "pos": "positive", "1": "positive", "negative": "negative", "neg": "negative", "0": "negative"})
    if labels.isna().any():
        found = sorted(result.loc[labels.isna(), "sentiment"].dropna().unique().tolist())
        raise ValueError(f"Unsupported sentiment labels {found}. Expected positive/negative or 1/0.")
    result["sentiment"] = labels
    result = result.drop_duplicates(subset=["review"], keep="first").reset_index(drop=True)
    return result, {"path": str(path), "rows_after_cleaning": len(result), "text_column": str(text_col), "label_column": str(label_col)}
