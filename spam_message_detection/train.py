"""Train and evaluate Spam/Ham classifiers using the UCI SMS Spam Collection."""
from pathlib import Path
import io
import zipfile
import urllib.request

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_dataset():
    """Download the public dataset once, then reuse the local copy."""
    DATA_DIR.mkdir(exist_ok=True)
    local_file = DATA_DIR / "SMSSpamCollection"

    if not local_file.exists():
        print("Downloading SMS Spam Collection dataset...")
        request = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            member = next(
                name for name in archive.namelist()
                if name.endswith("SMSSpamCollection")
            )
            local_file.write_bytes(archive.read(member))

    data = pd.read_csv(
        local_file, sep="\t", header=None, names=["label", "message"],
        encoding="utf-8"
    )
    data["label"] = data["label"].str.strip().str.lower()
    data["message"] = data["message"].fillna("").astype(str)
    data = data[data["label"].isin(["ham", "spam"])]
    return data


def build_pipeline(classifier):
    # TF-IDF converts text into numerical features. The model learns from them.
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            strip_accents="unicode"
        )),
        ("classifier", classifier)
    ])


def evaluate(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    scores = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Recall": recall_score(y_test, predictions, pos_label="spam", zero_division=0),
        "F1-score": f1_score(y_test, predictions, pos_label="spam", zero_division=0),
    }
    print(f"\n{name}")
    for metric, value in scores.items():
        print(f"{metric:12}: {value:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=["ham", "spam"], zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; order: ham, spam):")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
    return scores


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    data = load_dataset()
    print(f"Loaded {len(data)} messages.")
    print(data["label"].value_counts())

    x_train, x_test, y_train, y_test = train_test_split(
        data["message"], data["label"],
        test_size=0.20, random_state=42, stratify=data["label"]
    )

    models = {
        "Naive Bayes": build_pipeline(MultinomialNB()),
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(x_train, y_train)
        results[name] = evaluate(name, model, x_test, y_test)

    # Select the model with the higher Spam F1-score.
    best_name = max(results, key=lambda name: results[name]["F1-score"])
    best_model = models[best_name]
    model_path = MODEL_DIR / "spam_classifier.joblib"
    joblib.dump(best_model, model_path)

    pd.DataFrame(results).T.to_csv(ROOT / "evaluation_results.csv")
    print(f"\nBest model: {best_name}")
    print(f"Saved trained model to: {model_path}")
    print("Saved metrics to: evaluation_results.csv")


if __name__ == "__main__":
    main()
