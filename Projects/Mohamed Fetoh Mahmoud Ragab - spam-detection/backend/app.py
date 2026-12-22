import json

import joblib
from flask import Flask, jsonify, request

from gmail import create_blueprint
from train import METRICS_PATH, MODEL_PATH, train

app = Flask(__name__)

# Train on first start if there is no saved model yet
if not MODEL_PATH.exists():
    print("No saved model found, training...")
    train()
model = joblib.load(MODEL_PATH)


def classify(text):
    """Returns (label, confidence) for a piece of text."""
    spam_prob = float(model.predict_proba([text])[0][1])
    return ("spam", spam_prob) if spam_prob >= 0.5 else ("ham", 1 - spam_prob)


app.register_blueprint(create_blueprint(classify))


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify(error="Message is required."), 400
    if len(message) > 5000:
        return jsonify(error="Message is too long (max 5000 characters)."), 400

    label, confidence = classify(message)
    return jsonify(label=label, confidence=round(confidence, 4))


@app.get("/api/metrics")
def metrics():
    return jsonify(json.loads(METRICS_PATH.read_text()))


@app.get("/api/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
