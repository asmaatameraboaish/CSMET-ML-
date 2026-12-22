"""Evaluate persisted model artifacts once against the chronological untouched test split."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARTIFACTS, DATA_PROCESSED, RESULTS
from src.metrics import evaluate_ranker, rating_metrics

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--max-users", type=int, default=None, help="Diagnostic ranking sample only; omit for complete test evaluation.")
    args = parser.parse_args()
    required = [ARTIFACTS / "svd_model.joblib", ARTIFACTS / "content_model.joblib", ARTIFACTS / "popularity_model.joblib", ARTIFACTS / "model_metadata.json"]
    if any(not file.exists() for file in required): raise FileNotFoundError("Missing artifacts. Run `python scripts/train_models.py` first.")
    train = pd.read_csv(DATA_PROCESSED / "train.csv"); validation = pd.read_csv(DATA_PROCESSED / "validation.csv"); test = pd.read_csv(DATA_PROCESSED / "test.csv")
    history = pd.concat([train, validation], ignore_index=True)
    model = joblib.load(ARTIFACTS / "svd_model.joblib"); content = joblib.load(ARTIFACTS / "content_model.joblib"); popularity = joblib.load(ARTIFACTS / "popularity_model.joblib")
    catalog = content.movie_ids.astype(int).tolist(); alpha = json.loads((ARTIFACTS / "model_metadata.json").read_text())["selected_hybrid_alpha"]
    results = {
        "evaluation_scope": "complete untouched chronological test set" if not args.max_users else f"diagnostic first {args.max_users} eligible users",
        "popularity": evaluate_ranker("popularity", history, test, catalog, popularity, content, max_users=args.max_users),
        "content": evaluate_ranker("content", history, test, catalog, popularity, content, max_users=args.max_users),
        "collaborative_svd": {**rating_metrics(model, test), **evaluate_ranker("cf", history, test, catalog, popularity, content, model, max_users=args.max_users)},
        # The hybrid combines ranking scores, not calibrated star-rating estimates.
        "hybrid": {**evaluate_ranker("hybrid", history, test, catalog, popularity, content, model, alpha, max_users=args.max_users), "rating_prediction_metrics": "not applicable: the hybrid is a ranking blend, not a 1-5 rating predictor"},
        "hybrid_alpha": alpha,
    }
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__": main()

