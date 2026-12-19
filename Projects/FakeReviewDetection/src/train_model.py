from pathlib import Path
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "reviews.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "fake_review_model.joblib"

def main():
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    required = ["review_text", "label", "rating", "user_review_count",
                "account_age_days", "product_review_count", "review_hour"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=["review_text", "label"])
    df["review_text"] = df["review_text"].astype(str)
    X = df[["review_text", "rating", "user_review_count", "account_age_days",
            "product_review_count", "review_hour"]]
    y = df["label"].astype(int)

    text_col = "review_text"
    numeric_cols = ["rating", "user_review_count", "account_age_days",
                    "product_review_count", "review_hour"]
    preprocess = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, lowercase=True), text_col),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols)
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\\n=== Evaluation ===")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, target_names=["Real", "Fake"], zero_division=0))

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title("Fake Review Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(ROOT / "confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Confusion matrix saved to: {ROOT / 'confusion_matrix.png'}")
    print("\\nNOTE: This starter dataset is synthetic and only proves the pipeline runs.")
    print("Do not report its scores as real-world model performance.")

if __name__ == "__main__":
    main()
