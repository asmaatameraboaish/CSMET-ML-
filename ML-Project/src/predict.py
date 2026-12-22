from pathlib import Path
import joblib
from src.train import MODELS

def load_model(name: str):
    if name not in {"naive_bayes", "logistic_regression"}:
        raise ValueError("Unknown model selection.")
    path = MODELS / f"{name}_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}. Run `python -m src.train` first.")
    return joblib.load(path)

def predict_review(text: str, model):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty review before predicting.")
    prediction = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    classes = list(model.named_steps["classifier"].classes_)
    return {"sentiment": prediction, "confidence": float(max(probabilities)), "probabilities": {str(label): float(prob) for label, prob in zip(classes, probabilities)}}
