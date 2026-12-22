import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

print("Loading spam.csv...")
df = pd.read_csv("spam.csv", encoding="latin-1")
print("Columns:", list(df.columns), "Rows:", len(df))

if {"v1", "v2"}.issubset(df.columns):
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
else:
    df = df.iloc[:, :2].copy()
    df.columns = ["label", "text"]

df = df.dropna(subset=["label", "text"]).copy()
df["label_num"] = df["label"].astype(str).str.lower().str.strip().map({"ham": 0, "spam": 1})
df = df.dropna(subset=["label_num"])
print("Clean rows:", len(df))

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].astype(str),
    df["label_num"],
    test_size=0.2,
    random_state=42,
    stratify=df["label_num"],
)

vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB(alpha=0.5)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

joblib.dump(model, "spam_model.joblib")
joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
print("DONE! Saved model & vectorizer.")
