"""Prepare data, select SVD/hybrid using validation only, and persist deployment artifacts."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARTIFACTS, DATA_PROCESSED, DATA_RAW, RANDOM_STATE, ensure_directories
from src.data import load_raw_data, save_processed, validate_and_clean
from src.models import ContentRecommender, PopularityModel, fit_svd
from src.preprocessing import build_eda, chronological_split
from src.metrics import evaluate_hybrid_weights, evaluate_ranker, rating_metrics

DEFAULT = {"n_factors": 100, "n_epochs": 30, "lr_all": .005, "reg_all": .02, "random_state": RANDOM_STATE}
EXPERIMENTS = [DEFAULT, {"n_factors": 60, "n_epochs": 25, "lr_all": .007, "reg_all": .03, "random_state": RANDOM_STATE}]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Use first 100 validation users for a quick plumbing check; never use this output as final evaluation.")
    args = parser.parse_args()
    ensure_directories()
    raw = load_raw_data(DATA_RAW)
    ratings, movies, users, quality = validate_and_clean(*raw)
    save_processed(ratings, movies, users, DATA_PROCESSED)
    train, validation, test = chronological_split(ratings)
    train.to_csv(DATA_PROCESSED / "train.csv", index=False); validation.to_csv(DATA_PROCESSED / "validation.csv", index=False); test.to_csv(DATA_PROCESSED / "test.csv", index=False)
    content = ContentRecommender(movies)
    popularity = PopularityModel.fit(train)
    catalog = movies.movie_id.astype(int).tolist()
    history_validation = pd.concat([train, validation], ignore_index=True)
    max_users = 100 if args.fast else None
    experiments = []
    best_model, best_params, best_score = None, None, float("-inf")
    for params in EXPERIMENTS:
        model = fit_svd(train, params)
        result = {"params": params, **rating_metrics(model, validation)}
        rank = evaluate_ranker("cf", train, validation, catalog, popularity, content, model, max_users=max_users)
        result.update({f"validation_{key}": value for key, value in rank.items()})
        experiments.append(result)
        if rank["ndcg_at_10"] > best_score:
            best_model, best_params, best_score = model, params, rank["ndcg_at_10"]
    # Weight selection reuses the selected CF configuration, but validation is still untouched by fitting.
    weights = evaluate_hybrid_weights(train, validation, catalog, content, best_model, (.9, .8, .7, .6, .5, .4), max_users=max_users)
    selected_alpha = float(max(weights, key=lambda alpha: weights[alpha]["ndcg_at_10"]))
    # Deployment SVD gains the validation interactions only after all selection decisions are complete.
    final_model = fit_svd(history_validation, best_params)
    joblib.dump(final_model, ARTIFACTS / "svd_model.joblib")
    joblib.dump(content, ARTIFACTS / "content_model.joblib")
    joblib.dump(popularity, ARTIFACTS / "popularity_model.joblib")
    metadata = {"quality": quality.__dict__, "eda": build_eda(ratings, movies), "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)}, "svd_experiments": experiments, "hybrid_validation": weights, "selected_svd_params": best_params, "selected_hybrid_alpha": selected_alpha, "validation_mode": "quick sample" if args.fast else "all eligible users"}
    (ARTIFACTS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"selected_svd_params": best_params, "selected_hybrid_alpha": selected_alpha, "rows": metadata["split_rows"]}, indent=2))

if __name__ == "__main__": main()

