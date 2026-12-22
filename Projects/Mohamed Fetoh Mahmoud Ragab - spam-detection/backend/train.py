"""Trains the spam classifier and saves model.joblib + metrics.json.

Usage:
    python train.py            # Naive Bayes (default)
    python train.py lr         # Logistic Regression
"""
import csv
import json
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "messages.csv"
MODEL_PATH = BASE / "model.joblib"
METRICS_PATH = BASE / "metrics.json"


def load_data():
    texts, labels = [], []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(1 if row["label"].strip().lower() == "spam" else 0)
    return texts, labels


def build_model(kind="nb"):
    # Text preprocessing: lowercase, remove English stop words, unigrams + bigrams, TF-IDF weighting
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000) if kind == "lr" else MultinomialNB(alpha=0.1)
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def train(kind="nb"):
    texts, labels = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = build_model(kind)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "algorithm": "Logistic Regression" if kind == "lr" else "Naive Bayes",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1_score": round(f1_score(y_test, pred), 4),
    }
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return model, metrics


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "nb")
