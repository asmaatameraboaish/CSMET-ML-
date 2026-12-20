# Spam vs. Ham Detection using TF-IDF with Naive Bayes and Logistic Regression

import re # ^ search and replace in strings with Regex
from pathlib import Path # ^ work with files paths

import joblib # ^ save the model in a file
import matplotlib # ^ drawing library
matplotlib.use("Agg")  # ^ save the plot as an image without opening a window
import matplotlib.pyplot as plt # ^ for drawing
import pandas as pd # ^ work with tabels
from sklearn.feature_extraction.text import TfidfVectorizer # ^ transform letters to numbers
from sklearn.linear_model import LogisticRegression # ^ logistic regression model
from sklearn.naive_bayes import MultinomialNB # ^ naive bayes model
# ^ tools for rating the model results
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score, precision_score, recall_score)
# ^ spliting the dataset and test data
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent
DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


# * Load the dataset and remove duplicates
def load_data():
    path = BASE / "sms.tsv"
    source = path if path.exists() else DATA_URL
    df = pd.read_csv(source, sep="\t", header=None, names=["label", "message"], quoting=3)
    df = df.drop_duplicates(subset="message")  # ! Keeps the same message out of both train and test sets
    df["target"] = (df["label"] == "spam").astype(int)  # spam=1, ham=0
    return df


# * Text preprocessing
def clean_text(text):
    """Preprocess text: lowercase, and replace links and numbers with fixed tokens."""
    text = text.lower()
    text = re.sub(r"(https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"[£$€]", " moneytoken ", text)
    text = re.sub(r"\d{5,}", " longnumbertoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# * Pipeline: TF-IDF followed by the classifier
def build_model(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2)),
        ("clf", classifier),
    ])


def main():
    df = load_data()
    print(f"Number of messages: {len(df)}")
    print(df["label"].value_counts().to_string())

    # * Split the data: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["target"], test_size=0.2, stratify=df["target"], random_state=42)

    models = {
        "Naive Bayes": build_model(MultinomialNB(alpha=0.1)),
        "Logistic Regression": build_model(
            LogisticRegression(class_weight="balanced", alpha=0.1, max_iter=1000)),
    }

    # ? The best model is chosen by cross-validation on the training data only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores, results = {}, []
    for name, model in models.items():
        cv_scores[name] = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({
            "Model": name,
            "CV F1": cv_scores[name],
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        })

    print("\n=== Model Comparison ===")
    print(pd.DataFrame(results).round(4).to_string(index=False))

    best_name = max(cv_scores, key=cv_scores.get)
    best = models[best_name]
    pred = best.predict(X_test)
    print(f"\n=== Best Model: {best_name} ===")
    print(classification_report(y_test, pred, target_names=["Ham", "Spam"], digits=4))

    # * Save the confusion matrix and the trained model
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Ham", "Spam"], cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(BASE / "confusion_matrix.png", dpi=150)

    joblib.dump(best, BASE / "spam_model.joblib")

    print("=== Testing New Messages ===")
    examples = [
        "Congratulations! You have won a $1000 gift card. Click www.win-now.com to claim",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT! Your account is suspended. Call 09061701461 now",
        "Can you send me the lecture notes please?",
    ]
    for message, label in zip(examples, best.predict(examples)):
        print(f"[{'SPAM' if label else 'HAM '}] {message}")


if __name__ == "__main__":
    main()