import pickle


def load_artifacts(
    model_path: str = "spam_classifier.pkl",
    vectorizer_path: str = "tfidf_vectorizer.pkl",
):
    """Load the trained spam classifier and TF-IDF vectorizer."""
    with open(model_path, "rb") as model_file:
        model = pickle.load(model_file)
    with open(vectorizer_path, "rb") as vec_file:
        vectorizer = pickle.load(vec_file)
    return model, vectorizer


def predict_emails(emails: list[str]) -> list[str]:
    """Predict whether each email message is Spam or Ham."""
    model, vectorizer = load_artifacts()
    emails_vectorized = vectorizer.transform(emails)
    predictions = model.predict(emails_vectorized)
    return ["Spam" if pred == 1 else "Ham" for pred in predictions]


if __name__ == "__main__":
    sample_emails = [
        "Congratulations! You won a free iPhone. Click here now.",
        "Hey, are we still meeting tomorrow at 10 AM?",
        "URGENT! Claim your $1000 Walmart gift card today.",
    ]

    labels = predict_emails(sample_emails)
    for email, label in zip(sample_emails, labels):
        print(f"Email      : {email}")
        print(f"Prediction : {label}")
        print("-" * 70)
