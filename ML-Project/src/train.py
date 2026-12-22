from __future__ import annotations
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from src.data_loader import load_dataset, ROOT
from src.preprocessing import clean_text

MODELS = ROOT / "models"
ARTIFACTS = ROOT / "artifacts"
RANDOM_STATE = 42

def _pipeline(classifier):
    return Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean_text, tokenizer=str.split, token_pattern=None, lowercase=False, stop_words=None, max_features=50000, ngram_range=(1, 2), min_df=2, max_df=0.98, sublinear_tf=True, dtype="float32")), ("classifier", classifier)])

def train():
    MODELS.mkdir(exist_ok=True); ARTIFACTS.mkdir(exist_ok=True)
    data, source = load_dataset()
    print(f"Dataset: {source['path']} | text column: {source['text_column']} | label column: {source['label_column']}")
    print(f"Validated unique reviews: {len(data):,} | positive: {(data.sentiment == 'positive').sum():,} | negative: {(data.sentiment == 'negative').sum():,}")
    X_train, X_test, y_train, y_test = train_test_split(data.review, data.sentiment, test_size=0.2, random_state=RANDOM_STATE, stratify=data.sentiment)
    models = {"naive_bayes": _pipeline(MultinomialNB(alpha=0.5)), "logistic_regression": _pipeline(LogisticRegression(C=4.0, max_iter=1000, solver="liblinear", random_state=RANDOM_STATE))}
    metrics = {"dataset": source, "total_reviews": len(data), "positive_reviews": int((data.sentiment == "positive").sum()), "negative_reviews": int((data.sentiment == "negative").sum()), "train_size": len(X_train), "test_size": len(X_test), "random_state": RANDOM_STATE, "test_size_fraction": 0.2, "models": {}}
    for name, pipeline in models.items():
        print(f"Training {name} on {len(X_train):,} reviews...", flush=True)
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        metrics["models"][name] = {"accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred, pos_label="positive", zero_division=0), "recall": recall_score(y_test, pred, pos_label="positive", zero_division=0), "f1": f1_score(y_test, pred, pos_label="positive", zero_division=0), "confusion_matrix": confusion_matrix(y_test, pred, labels=["negative", "positive"]).tolist(), "classification_report": classification_report(y_test, pred, labels=["negative", "positive"], target_names=["negative", "positive"], output_dict=True, zero_division=0)}
        joblib.dump(pipeline, MODELS / f"{name}_model.joblib", compress=3)
    metrics["best_model"] = max(metrics["models"], key=lambda key: metrics["models"][key]["f1"])
    metrics["label_order"] = ["negative", "positive"]
    (MODELS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ARTIFACTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Persist actual results as shareable, reproducible evaluation charts.
    sns.set_theme(style="whitegrid", palette=["#3E8E7E", "#123B36"], rc={"figure.facecolor":"#E4EEEA", "axes.facecolor":"#E4EEEA", "axes.edgecolor":"#A9CDB8", "grid.color":"#A9CDB8", "text.color":"#123B36", "axes.labelcolor":"#123B36", "xtick.color":"#123B36", "ytick.color":"#123B36", "axes.titlecolor":"#123B36"})
    scores = pd.DataFrame([{ "Model": name.replace("_", " ").title(), "Metric": metric.title(), "Score": values[metric] } for name, values in metrics["models"].items() for metric in ("accuracy", "precision", "recall", "f1")])
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=scores, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set(title="IMDb Review Model Comparison", ylim=(0, 1), ylabel="Score", xlabel="")
    fig.tight_layout(); fig.savefig(ARTIFACTS / "model_comparison.png", dpi=180); plt.close(fig)
    for key, values in metrics["models"].items():
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(values["confusion_matrix"], annot=True, fmt="d", cmap=sns.color_palette(["#E4EEEA", "#A9CDB8", "#3E8E7E", "#123B36"], as_cmap=True), xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
        ax.set(title=f"{key.replace('_', ' ').title()} Confusion Matrix", xlabel="Predicted", ylabel="Actual")
        fig.tight_layout(); fig.savefig(ARTIFACTS / f"{key}_confusion_matrix.png", dpi=180); plt.close(fig)
    print(json.dumps({"best_model": metrics["best_model"], "models": {k: {m: round(v[m], 4) for m in ("accuracy", "precision", "recall", "f1")} for k,v in metrics["models"].items()}}, indent=2))
    return metrics

if __name__ == "__main__":
    train()
