import math
import os
import pickle
import re
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Email Spam Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

model = None
vectorizer = None


@app.on_event("startup")
def load_ml_artifacts() -> None:
    global model, vectorizer
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)


class EmailRequest(BaseModel):
    message: str = ""
    body: str = ""


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    indicators: List[str]


SPAM_CUE_PATTERNS = [
    (r"\b(free|win|winner|won|prize|claim|reward|gift\s*card)\b", "Promotional or prize-claim language"),
    (r"\b(urgent|immediately|act\s*now|limited\s*time|expires)\b", "High-urgency call to action"),
    (r"\b(click\s*here|verify\s*your|account\s*suspended|password)\b", "Suspicious link or account-verification prompt"),
    (r"[\$\£\€]\s?\d+", "Monetary amount mentioned"),
    (r"https?://\S+|www\.\S+", "Contains external URL"),
    (r"!{2,}|[A-Z]{4,}", "Excessive punctuation or all-caps emphasis"),
]


def extract_indicators(text: str, vector, predicted_label: int) -> List[str]:
    indicators: List[str] = []

    if predicted_label == 1:
        for pattern, description in SPAM_CUE_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                indicators.append(description)
    else:
        if not re.search(r"\b(free|urgent|claim|winner)\b", text, flags=re.IGNORECASE):
            indicators.append("No high-risk promotional or urgency keywords detected")
        if not re.search(r"https?://\S+|www\.\S+", text, flags=re.IGNORECASE):
            indicators.append("No suspicious external URLs detected")

    if vectorizer is not None:
        feature_names = vectorizer.get_feature_names_out()
        nonzero_indices = vector.nonzero()[1]
        if len(nonzero_indices) > 0:
            scores = [(feature_names[i], vector[0, i]) for i in nonzero_indices]
            scores.sort(key=lambda item: item[1], reverse=True)
            top_terms = [term for term, _ in scores[:4]]
            if top_terms:
                indicators.append(f"Top weighted tokens: {', '.join(top_terms)}")

    return indicators[:5]


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/styles.css")
def serve_styles():
    return FileResponse(BASE_DIR / "styles.css", media_type="text/css")


@app.get("/App.jsx")
def serve_app_jsx():
    return FileResponse(BASE_DIR / "App.jsx", media_type="text/babel")


@app.post("/predict", response_model=PredictionResponse)
def predict_email(payload: EmailRequest):
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="ML model or vectorizer is not loaded.")

    text = (payload.message or payload.body).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Email message must not be empty.")

    text_vector = vectorizer.transform([text])
    raw_pred = int(model.predict(text_vector)[0])
    prediction = "spam" if raw_pred == 1 else "ham"

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(text_vector)[0]
        confidence = float(probs[raw_pred])
    elif hasattr(model, "decision_function"):
        margin = float(model.decision_function(text_vector)[0])
        prob_spam = 1.0 / (1.0 + math.exp(-margin))
        confidence = prob_spam if raw_pred == 1 else (1.0 - prob_spam)
    else:
        confidence = 1.0

    indicators = extract_indicators(text, text_vector, raw_pred)

    return PredictionResponse(
        prediction=prediction,
        confidence=round(confidence, 4),
        indicators=indicators,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
