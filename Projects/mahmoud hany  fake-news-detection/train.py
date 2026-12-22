#!/usr/bin/env python3
"""
Fake News Detection - training script.

The script does the whole pipeline in one run:
    1. loads a labelled dataset (Fake.csv + True.csv, or the bundled sample),
    2. cleans the text,
    3. turns the text into TF-IDF features,
    4. trains Logistic Regression and Multinomial Naive Bayes,
    5. measures Accuracy, Precision, Recall and F1-score,
    6. saves confusion matrices, a comparison chart and a top words chart,
    7. saves the best model and the vectoriser with joblib so app.py can load them.

Run:
    python train.py              # full dataset if present, else the bundled sample
    python train.py --sample     # force the bundled sample
"""

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend, we only save figures to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# 0 = real news, 1 = fake / misleading news. The "fake" class is the positive class
# in every metric, because it is the class we care about catching.
LABEL_REAL = 0
LABEL_FAKE = 1
LABEL_NAMES = ["real", "fake"]


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_dataset(data_dir: Path = DATA_DIR, force_sample: bool = False) -> pd.DataFrame:
    """Load the labelled news data.

    Returns a DataFrame with the columns: title, text, label.
    label = 1 means fake, label = 0 means real.

    Priority:
      1. data/Fake.csv + data/True.csv (the full ISOT dataset, 44,898 articles)
      2. data/sample_news.csv (a small balanced sample that ships with the repo)
    """
    fake_path = data_dir / "Fake.csv"
    true_path = data_dir / "True.csv"
    sample_path = data_dir / "sample_news.csv"

    if not force_sample and fake_path.exists() and true_path.exists():
        fake_df = pd.read_csv(fake_path)
        true_df = pd.read_csv(true_path)
        fake_df["label"] = LABEL_FAKE
        true_df["label"] = LABEL_REAL
        df = pd.concat([fake_df, true_df], ignore_index=True)
        df = df[["title", "text", "label"]]
        df.attrs["dataset_name"] = "ISOT Fake and Real News (full)"
    elif sample_path.exists():
        df = pd.read_csv(sample_path)
        df = df[["title", "text", "label"]]
        df.attrs["dataset_name"] = "ISOT Fake and Real News (bundled 600 article sample)"
    else:
        raise FileNotFoundError(
            "No data found. Run 'python data/download_data.py' to fetch the full "
            "dataset, or make sure data/sample_news.csv exists."
        )

    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["full_text"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()

    # A handful of rows have an almost empty body; they teach the model nothing.
    before = len(df)
    df = df[df["full_text"].str.len() >= 50].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with fewer than 50 characters of text.")

    print(f"Dataset: {df.attrs['dataset_name']}")
    print(f"Rows: {len(df)}  |  fake: {int((df.label == LABEL_FAKE).sum())}  "
          f"|  real: {int((df.label == LABEL_REAL).sum())}")
    return df


# ---------------------------------------------------------------------------
# 2. Text cleaning
# ---------------------------------------------------------------------------
# clean_text() and strip_source_markers() live in text_utils.py so that train.py,
# app.py and the notebook all clean text in exactly the same way.
from text_utils import clean_text, strip_source_markers  # noqa: E402


def add_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply clean_text to the whole dataset and return a new column."""
    df = df.copy()
    df["clean_text"] = df["full_text"].map(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Features + models
# ---------------------------------------------------------------------------
def build_vectorizer(max_features: int = 50000) -> TfidfVectorizer:
    """TF-IDF with unigrams and bigrams, English stop words removed."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )


def build_models() -> dict:
    """The two models compared in this project."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, solver="liblinear", max_iter=1000, random_state=42
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
    }


def evaluate_model(model, x_test, y_test) -> dict:
    """Accuracy, Precision, Recall and F1 for the fake class, plus the predictions."""
    y_pred = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", pos_label=LABEL_FAKE, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], LABEL_NAMES)
    ax.set_yticks([0, 1], LABEL_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix - {model_name}")
    threshold = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=12,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, out_path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    models = results["model"].tolist()
    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, model_name in enumerate(models):
        row = results[results["model"] == model_name].iloc[0]
        values = [row[m] * 100 for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, values, width, label=model_name)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Model comparison on the test set")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_features(vectorizer, model, out_path: Path, top_n: int = 15) -> None:
    """Show the words that push the model towards each class (Logistic Regression)."""
    if not hasattr(model, "coef_"):
        return
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    top_fake = np.argsort(coefs)[-top_n:][::-1]
    top_real = np.argsort(coefs)[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, idx, title, color in (
        (axes[0], top_fake, "Words pushing towards FAKE", "#c0392b"),
        (axes[1], top_real, "Words pushing towards REAL", "#1e8449"),
    ):
        values = coefs[idx]
        ax.barh(range(len(idx)), values, color=color)
        ax.set_yticks(range(len(idx)), feature_names[idx])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Coefficient value")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Most influential words (Logistic Regression)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Leakage experiment
# ---------------------------------------------------------------------------
def _fit_and_score(texts: pd.Series, labels: pd.Series, test_size: float,
                   max_features: int) -> dict:
    """Fit the whole pipeline on one column of text and return the scores."""
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels,
    )
    vectorizer = build_vectorizer(max_features)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    model = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42)
    model.fit(x_train_vec, y_train)
    scores = evaluate_model(model, x_test_vec, y_test)
    return {k: v for k, v in scores.items() if k != "y_pred"}


def leakage_experiment(df: pd.DataFrame, test_size: float, max_features: int,
                       n_rows: int = 8000) -> dict:
    """Measure how much of the accuracy comes from publisher markers.

    We take the same balanced subsample twice and train the identical pipeline on it:
    once on the normal cleaned text, and once after removing markers such as
    "reuters" and "featured image via". If accuracy stays high, the model learned
    language. If it drops a lot, a large part of the score was a shortcut.

    The experiment runs on a subsample so it fits in memory on a small laptop.
    """
    print(f"\nLeakage experiment on {n_rows:,} articles ...")
    work = df[["clean_text", "label"]].copy()
    if len(work) > n_rows:
        per_class = n_rows // 2
        parts = [g.sample(n=min(per_class, len(g)), random_state=42)
                 for _, g in work.groupby("label")]
        work = pd.concat(parts, ignore_index=True)
    work["without_markers"] = work["clean_text"].map(strip_source_markers)
    work = work[work["without_markers"].str.len() > 0].reset_index(drop=True)

    with_markers = _fit_and_score(work["clean_text"], work["label"], test_size, max_features)
    without_markers = _fit_and_score(work["without_markers"], work["label"], test_size, max_features)

    result = {
        "n_rows": int(len(work)),
        "accuracy_with_markers": with_markers["accuracy"],
        "accuracy_without_markers": without_markers["accuracy"],
        "f1_with_markers": with_markers["f1"],
        "f1_without_markers": without_markers["f1"],
        "accuracy_drop": with_markers["accuracy"] - without_markers["accuracy"],
    }
    print(f"  With markers    -> accuracy {result['accuracy_with_markers']:.4f} "
          f"F1 {result['f1_with_markers']:.4f}")
    print(f"  Without markers -> accuracy {result['accuracy_without_markers']:.4f} "
          f"F1 {result['f1_without_markers']:.4f}")
    print(f"  Drop in accuracy: {result['accuracy_drop']:.4f}")
    return result


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train fake news detection models.")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--sample", action="store_true",
                        help="Use the bundled sample even if the full dataset exists.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--no-leakage-check", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. data
    df = load_dataset(data_dir, force_sample=args.sample)
    dataset_name = df.attrs.get("dataset_name", "unknown")

    # 2. cleaning
    print("\nCleaning text ...")
    df = add_clean_columns(df)
    print("Example before:", df["full_text"].iloc[0][:120].replace("\n", " "))
    print("Example after :", df["clean_text"].iloc[0][:120])

    # 3. split
    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=args.test_size, random_state=42, stratify=df["label"],
    )
    print(f"\nTrain rows: {len(x_train)}  |  Test rows: {len(x_test)}")

    # 4. TF-IDF
    print("Fitting TF-IDF ...")
    vectorizer = build_vectorizer(args.max_features)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    print(f"TF-IDF matrix: train {x_train_vec.shape}, test {x_test_vec.shape}")

    # 5. train + evaluate
    rows = []
    reports = {}
    trained = {}
    for name, model in build_models().items():
        print(f"\nTraining {name} ...")
        model.fit(x_train_vec, y_train)
        scores = evaluate_model(model, x_test_vec, y_test)
        trained[name] = model
        rows.append({
            "model": name,
            "accuracy": scores["accuracy"],
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1"],
        })
        reports[name] = classification_report(
            y_test, scores["y_pred"], target_names=LABEL_NAMES, digits=4
        )
        cm = confusion_matrix(y_test, scores["y_pred"])
        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(cm, name, RESULTS_DIR / f"confusion_matrix_{slug}.png")
        (RESULTS_DIR / f"classification_report_{slug}.txt").write_text(
            f"Model: {name}\nDataset: {dataset_name}\n\n"
            f"Accuracy: {scores['accuracy']:.4f}\n\n{reports[name]}",
            encoding="utf-8",
        )
        print(f"  Accuracy : {scores['accuracy']:.4f}")
        print(f"  Precision: {scores['precision']:.4f}")
        print(f"  Recall   : {scores['recall']:.4f}")
        print(f"  F1-score : {scores['f1']:.4f}")
        print(reports[name])

    n_features = int(x_train_vec.shape[1])
    del x_train_vec, x_test_vec
    gc.collect()

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    plot_model_comparison(results, RESULTS_DIR / "model_comparison.png")

    # 6. best model
    best_row = results.sort_values("f1", ascending=False).iloc[0]
    best_name = best_row["model"]
    best_model = trained[best_name]
    print(f"\nBest model: {best_name} (F1 = {best_row['f1']:.4f})")

    plot_top_features(vectorizer, best_model, RESULTS_DIR / "top_features.png")

    joblib.dump(best_model, MODELS_DIR / "model.joblib", compress=3)
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib", compress=3)

    # 7. leakage check
    leakage = None
    if not args.no_leakage_check and len(df) >= 2000:
        leakage = leakage_experiment(df, args.test_size, args.max_features)

    # 8. metadata for the app
    info = {
        "model_name": best_name,
        "dataset": dataset_name,
        "rows_used": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "n_features": n_features,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "labels": {"0": "real", "1": "fake"},
        "metrics": {
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
        },
        "all_models": rows,
        "leakage_experiment": leakage,
    }
    (MODELS_DIR / "model_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nSaved:")
    print(f"  {MODELS_DIR / 'model.joblib'}")
    print(f"  {MODELS_DIR / 'vectorizer.joblib'}")
    print(f"  {MODELS_DIR / 'model_info.json'}")
    print(f"  {RESULTS_DIR}/*.png, metrics.csv, classification_report_*.txt")
    print("\nDone. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
