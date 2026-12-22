"""Train the scam/ham classifier and save it to model/model.joblib."""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "emails.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.joblib")
RANDOM_STATE = 42


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                 max_features=120000, dtype=np.float32,
                                 strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                 sublinear_tf=True, max_features=120000,
                                 dtype=np.float32)),
    ])
    return Pipeline([
        ("features", features),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), cv=3, ensemble=False)),
    ])


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(DATA_PATH)
    X = df["text"].map(clean_text)
    y = df["label"].astype(int)
    print(f"loaded {len(df)} emails (spam={int(y.sum())}, ham={int((y == 0).sum())})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"train={len(X_train)} test={len(X_test)}")

    model = build_model()
    model.fit(X_train, y_train)
    print(f"trained in {time.time() - t0:.0f}s")

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
        "dataset_size": int(len(df)),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))
    print("confusion matrix [[tn fp] [fn tp]]:")
    print(confusion_matrix(y_test, pred))

    joblib.dump({"pipeline": model, "metrics": metrics,
                 "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}, MODEL_PATH, compress=3)
    print(f"saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
