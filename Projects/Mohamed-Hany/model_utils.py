"""Text preprocessing, TF-IDF + model training, and evaluation for Fake News Detection."""
import os
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "news_dataset.csv")
MODEL_PATH = os.path.join(BASE, "model.joblib")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "to", "from", "in", "on", "at", "by", "for",
    "of", "about", "as", "into", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "this",
    "that", "these", "those", "it", "its", "my", "your", "his", "her", "our", "their",
    "في", "من", "إلى", "على", "عن", "مع", "و", "أو", "ثم", "هذا", "هذه", "ذلك", "التي", "الذي",
}

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\u0600-\u06FF\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(words)

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["clean_text"] = df["text"].apply(clean_text)
    y = (df["label"].str.lower() == "fake").astype(int)  # 1 = Fake, 0 = Real
    return df, df["clean_text"], y

def build_pipeline(algo: str = "Logistic Regression") -> Pipeline:
    clf = LogisticRegression(max_iter=1000, random_state=42) if algo == "Logistic Regression" else MultinomialNB()
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", clf),
    ])

def train_and_save(algo: str = "Logistic Regression"):
    _, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    results = []
    trained = {}
    for name in ["Logistic Regression", "Naive Bayes"]:
        pipe = build_pipeline(name)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "F1-score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        })
        trained[name] = pipe

    results.sort(key=lambda r: (r["F1-score"], r["Accuracy"]), reverse=True)
    selected = results[0]["Model"] if algo == "best" else algo
    sel_metrics = next(r for r in results if r["Model"] == selected)
    metrics = {
        "algorithm": selected,
        "accuracy": sel_metrics["Accuracy"],
        "precision": sel_metrics["Precision"],
        "recall": sel_metrics["Recall"],
        "f1": sel_metrics["F1-score"],
        "confusion_matrix": sel_metrics["confusion_matrix"],
        "comparison": results,
    }
    joblib.dump({"pipeline": trained[selected], "metrics": metrics}, MODEL_PATH)
    return trained[selected], metrics

def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save("best")
    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle["pipeline"], bundle["metrics"]
    except Exception:
        return train_and_save("best")
