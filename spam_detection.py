import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------
# 1. Load Dataset (Spam vs. Ham)
# ---------------------------------------------------------
# Option A: Use a real CSV dataset (e.g., from Kaggle)
# Make sure your CSV has 'label' ('spam'/'ham') and 'message' columns.
# df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
# df.columns = ["label", "message"]

# Option B: Built-in sample dataset for instant testing
data = {
    "label": [
        "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham",
        "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham",
        "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham"
    ],
    "message": [
        "Congratulations! You have won a $1,000 Walmart gift card. Click here to claim now!",
        "Hey, are we still meeting at the coffee shop at 5 PM today?",
        "URGENT! Your bank account has been suspended. Verify your password immediately.",
        "Can you send me the notes from today's machine learning lecture?",
        "Free entry in 2 a weekly competition to win FA Cup final tickets! Text WIN to 87121.",
        "Mom said dinner will be ready at 7:30. Don't forget to bring the bread.",
        "Limited time offer! Get 90% off luxury watches. Buy now before stock runs out!",
        "Please find attached the quarterly project report for your review.",
        "You have been selected for a cash prize of $5000. Reply YES to receive your reward.",
        "I'll call you back in 10 minutes, just finishing up a meeting.",
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize!",
        "Did you finish the assignment for Professor Ahmed's class?",
        "Claim your free iPhone 15 now! Just pay $1.99 for shipping at our link.",
        "Let's play football this Friday afternoon if the weather is good.",
        "Exclusive deal: Lose 20 pounds in 1 week with this miracle pill! Order today.",
        "Happy birthday! Wishing you a wonderful year ahead.",
        "Act now! Pre-approved personal loan up to $50,000 with 0% interest.",
        "Could you double-check the calculations on slide 4 before we submit?",
        "Hot singles in your area want to meet you tonight. Click this link!",
        "Remember to pick up the groceries on your way home from work.",
        "Your package could not be delivered. Update your payment info at http://fake-link.com",
        "Thanks for your help yesterday, the presentation went really well.",
        "Earn $500 a day working from home! No experience required. Sign up now!",
        "Are you free for a quick Zoom call tomorrow morning to discuss the dataset?"
    ],
}
df = pd.DataFrame(data)

# Encode labels: ham -> 0, spam -> 1
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})


# ---------------------------------------------------------
# 2. Text Preprocessing
# ---------------------------------------------------------
def preprocess_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # Remove punctuation and numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    # Remove extra whitespace and English stop words
    tokens = [
        word for word in text.split()
        if word not in ENGLISH_STOP_WORDS and len(word) > 1
    ]
    return " ".join(tokens)


df["clean_message"] = df["message"].apply(preprocess_text)


# ---------------------------------------------------------
# 3. Train / Test Split & TF-IDF Feature Extraction
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"],
    df["label_num"],
    test_size=0.25,
    random_state=42,
    stratify=df["label_num"],
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ---------------------------------------------------------
# 4. Train & Evaluate Models
# ---------------------------------------------------------
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(random_state=42),
}

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n{'=' * 45}")
    print(f"Model: {name}")
    print(f"{'=' * 45}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"], zero_division=0))


# ---------------------------------------------------------
# 5. Predict on New Messages
# ---------------------------------------------------------
best_model = models["Multinomial Naive Bayes"]

def predict_email(text: str) -> str:
    cleaned = preprocess_text(text)
    vec = vectorizer.transform([cleaned])
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0][pred]
    label = "SPAM" if pred == 1 else "HAM"
    return f"{label} (confidence: {prob:.2%})"


print("\n--- Live Prediction Tests ---")
test_emails = [
    "Congratulations! Claim your free $500 Amazon gift card by clicking here.",
    "Hi team, the meeting has been moved to 3 PM in room 204.",
]
for email in test_emails:
    print(f"Message: {email}")
    print(f"Result : {predict_email(email)}\n")