"""Train and compare the Fridge Rescue waste-risk classifiers.

Usage:
    python src/train.py --data data/final_food_waste_dataset_v2.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TARGET = "waste_risk"
NUMERIC = ["QUANTITY", "SALES_VALUE", "estimated_shelf_life"]
CATEGORICAL = ["COMMODITY_DESC", "final_category"]
LABELS = ["Low", "Medium", "High"]


def load(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, low_memory=False).drop_duplicates()
    data = df[NUMERIC + CATEGORICAL + [TARGET]].copy()
    data[TARGET] = data[TARGET].astype(str).str.strip().str.title()
    data = data[data[TARGET].isin(LABELS)]
    for c in NUMERIC:
        data[c] = pd.to_numeric(data[c], errors="coerce")
        data[c] = data[c].fillna(data[c].median())
    data[CATEGORICAL] = data[CATEGORICAL].fillna("Unknown")
    return data, df.loc[data.index, "household_key"]


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def main(data_path: str, sample_size: int = 200_000) -> None:
    data, households = load(data_path)
    sample = data.sample(n=min(sample_size, len(data)), random_state=42)
    X, y = sample[NUMERIC + CATEGORICAL], sample[TARGET]

    # Split by household so no customer appears in both train and test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr, te = next(gss.split(X, y, groups=households.loc[sample.index]))
    X_train, X_test, y_train, y_test = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]

    models = {
        "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=5,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=42),
    }
    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)]).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Macro Precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "Macro Recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
        })
        fitted[name] = pipe
        print(f"{name:20s} acc={rows[-1]['Accuracy']:.4f}  macro-F1={rows[-1]['Macro F1']:.4f}")

    results = pd.DataFrame(rows)
    best = results.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    print(f"\nBest model: {best}\n")
    print(classification_report(y_test, fitted[best].predict(X_test), labels=LABELS, zero_division=0))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    joblib.dump(fitted[best], ROOT / "models" / "fridge_rescue_model.pkl")
    results.to_csv(ROOT / "results" / "model_comparison.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "final_food_waste_dataset_v2.csv"))
    ap.add_argument("--sample-size", type=int, default=200_000)
    a = ap.parse_args()
    main(a.data, a.sample_size)
