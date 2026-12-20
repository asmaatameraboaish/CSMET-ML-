"""
Fake News Detection - التدريب والتقييم
الاستخدام:  python train.py
المطلوب: ملفي Fake.csv و True.csv داخل فولدر data/
"""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)

from utils import clean_text

DATA_DIR = "data"
RANDOM_STATE = 42


def load_data():
    fake = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    true = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake["label"] = 0   # 0 = Fake
    true["label"] = 1   # 1 = Real
    df = pd.concat([fake, true], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df.drop_duplicates(subset="content")
    return df[["content", "label"]].sample(frac=1, random_state=RANDOM_STATE)


def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, stop_words="english",
                                  ngram_range=(1, 2), max_features=50000, min_df=2)),
        ("clf", classifier),
    ])


def main():
    df = load_data()
    print(f"Dataset size: {len(df)} | Real: {(df.label==1).sum()} | Fake: {(df.label==0).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2,
        random_state=RANDOM_STATE, stratify=df["label"])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
    }

    results, best_name, best_f1, best_model = [], None, -1, None
    os.makedirs("outputs", exist_ok=True)

    for name, clf in models.items():
        print(f"\n===== Training {name} =====")
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
        }
        results.append(row)
        print(classification_report(y_test, pred, target_names=["Fake", "Real"], digits=4))

        # Confusion Matrix
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["Fake", "Real"], cmap="Blues")
        disp.ax_.set_title(f"Confusion Matrix - {name}")
        plt.savefig(f"outputs/confusion_matrix_{name.replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
        plt.close()

        if row["F1-score"] > best_f1:
            best_name, best_f1, best_model = name, row["F1-score"], pipe

    table = pd.DataFrame(results).round(4)
    print("\n===== Comparison =====")
    print(table.to_string(index=False))
    table.to_csv("outputs/results.csv", index=False)

    joblib.dump(best_model, "model.joblib")
    print(f"\nBest model: {best_name} (F1={best_f1:.4f}) -> saved to model.joblib")


if __name__ == "__main__":
    main()
