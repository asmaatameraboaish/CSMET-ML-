"""Training, advanced text cleaning, multi-model comparison, and loading helpers."""
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "spam_emails.csv")
MODEL_PATH = os.path.join(BASE, "model.joblib")

# حروف الجر وكلمات التوقف (الإنجليزية + العربية) لإزالتها أثناء تنظيف النصوص
ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "without",
    "to", "from", "in", "on", "at", "by", "for", "of", "about", "as", "into",
    "like", "through", "after", "over", "between", "out", "against", "during",
    "before", "under", "around", "among", "is", "am", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "this",
    "that", "these", "those", "it", "its", "my", "your", "his", "her", "our",
    "their", "me", "you", "him", "us", "them", "we", "they", "i", "he", "she",
}

ARABIC_STOPWORDS = {
    "في", "من", "إلى", "الى", "على", "عن", "مع", "حتى", "منذ", "مذ", "عدا",
    "خلا", "حاشا", "و", "ف", "ثم", "أو", "او", "أم", "ام", "بل", "لكن", "لا",
    "يا", "هو", "هي", "هم", "هن", "أنا", "انا", "نحن", "أنت", "انت", "أنتم",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين", "ما", "ماذا", "كيف",
    "متى", "أين", "اين", "لماذا", "كل", "بعض", "غير", "كان", "كانت", "إن", "ان",
}

ALL_STOPWORDS = ENGLISH_STOPWORDS | ARABIC_STOPWORDS

AVAILABLE_MODELS = [
    "Naive Bayes",
    "Logistic Regression",
    "Decision Tree",
    "Linear SVM",
    "XGBoost",
]


def clean_text(text: str) -> str:
    """
    تنظيف شامل للنصوص:
    1. تحويل الحروف الإنجليزية إلى صغيرة (Lowercasing)
    2. إزالة الروابط (URLs) وعناوين البريد الإلكتروني
    3. إزالة علامات الترقيم والأرقام والرموز الخاصة
    4. إزالة حروف الجر وكلمات التوقف (Stopwords) بالعربية والإنجليزية
    5. إزالة الكلمات المكونة من حرف واحد والمسافات الزائدة
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\u0600-\u06FF\s]", " ", text)
    words = text.split()
    cleaned_words = [w for w in words if w not in ALL_STOPWORDS and len(w) > 1]
    return " ".join(cleaned_words)


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["clean_message"] = df["message"].apply(clean_text)
    y = (df["label"].str.lower() == "spam").astype(int)  # 1 = Spam, 0 = Ham
    return df, df["clean_message"], y


def build_classifier(algo: str):
    if algo == "Naive Bayes":
        return MultinomialNB()
    elif algo == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    elif algo == "Decision Tree":
        return DecisionTreeClassifier(random_state=42, max_depth=12)
    elif algo == "Linear SVM":
        # CalibratedClassifierCV يعطي LinearSVC خاصية predict_proba لحساب نسبة الثقة
        return CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000), cv=3)
    elif algo == "XGBoost":
        if HAS_XGB:
            return XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=42,
            )
        # بديل مطابق عند عدم تثبيت حزمة xgboost
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    else:
        return MultinomialNB()


def build_pipeline(algo: str) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", build_classifier(algo)),
    ])


def evaluate_all_models():
    """يدرّب كل الخوارزميات الخمس، يقارن بينهم، ويرجّع جدول المقارنة وأفضل موديل."""
    _, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    results = []
    trained_pipes = {}

    for algo in AVAILABLE_MODELS:
        pipe = build_pipeline(algo)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()

        results.append({
            "Model": algo,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-score": round(f1, 4),
            "confusion_matrix": cm,
        })
        trained_pipes[algo] = pipe

    # ترتيب النماذج حسب F1-score ثم Accuracy لاختيار الأفضل
    results.sort(key=lambda r: (r["F1-score"], r["Accuracy"]), reverse=True)
    best_algo = results[0]["Model"]
    return best_algo, trained_pipes[best_algo], results


def train_and_save(algo: str = "best"):
    best_algo, best_pipe, all_results = evaluate_all_models()
    selected_algo = best_algo if algo == "best" else algo

    if selected_algo != best_algo:
        _, X, y = load_data()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        pipe = build_pipeline(selected_algo)
        pipe.fit(X_train, y_train)
    else:
        pipe = best_pipe

    selected_metrics = next(r for r in all_results if r["Model"] == selected_algo)
    metrics = {
        "algorithm": selected_algo,
        "best_model": best_algo,
        "accuracy": selected_metrics["Accuracy"],
        "precision": selected_metrics["Precision"],
        "recall": selected_metrics["Recall"],
        "f1": selected_metrics["F1-score"],
        "confusion_matrix": selected_metrics["confusion_matrix"],
        "comparison": all_results,
        "using_native_xgb": HAS_XGB,
    }

    joblib.dump({"pipeline": pipe, "metrics": metrics}, MODEL_PATH)
    return pipe, metrics


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save("best")
    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle["pipeline"], bundle["metrics"]
    except Exception:
        return train_and_save("best")
