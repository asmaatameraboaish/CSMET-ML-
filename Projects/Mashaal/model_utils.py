"""Training + loading helpers. Shared by train.py and app.py."""
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "breast_cancer.csv")
MODEL_PATH = os.path.join(BASE, "model.joblib")


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(["id", "diagnosis", "Unnamed: 32"], axis=1, errors="ignore")
    y = (df["diagnosis"] == "M").astype(int)  # 1 = Malignant, 0 = Benign
    return df, X, y


def train_and_save():
    _, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # Pipeline = scaler + model together, so scaling can never be forgotten.
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "features": list(X.columns),
    }
    joblib.dump({"pipeline": pipe, "metrics": metrics}, MODEL_PATH)
    return pipe, metrics


def load_model():
    """Load saved model; retrain automatically if missing or incompatible."""
    try:
        obj = joblib.load(MODEL_PATH)
        return obj["pipeline"], obj["metrics"]
    except Exception:
        return train_and_save()
