from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fake_review_model.joblib"
app = Flask(__name__)

def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        model = load_model()
        if model is None:
            error = "Model not found. Run: python src/train_model.py"
        else:
            review_text = request.form.get("review_text", "").strip()
            if not review_text:
                error = "Please enter review text."
            else:
                try:
                    row = pd.DataFrame([{
                        "review_text": review_text,
                        "rating": float(request.form.get("rating", 5)),
                        "user_review_count": int(request.form.get("user_review_count", 1)),
                        "account_age_days": int(request.form.get("account_age_days", 30)),
                        "product_review_count": int(request.form.get("product_review_count", 1)),
                        "review_hour": int(request.form.get("review_hour", 12))
                    }])
                    pred = int(model.predict(row)[0])
                    probs = model.predict_proba(row)[0]
                    result = {
                        "label": "Likely fake" if pred == 1 else "Likely real",
                        "confidence": round(float(max(probs)) * 100, 1),
                        "note": "Prediction is experimental and must not be treated as proof."
                    }
                except Exception as exc:
                    error = f"Could not analyze review: {exc}"
    return render_template("index.html", result=result, error=error)

if __name__ == "__main__":
    app.run(debug=True)
