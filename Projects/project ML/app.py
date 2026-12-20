import joblib
from flask import Flask, render_template_string, request

app = Flask(__name__)

model = joblib.load("spam_model.joblib")
vectorizer = joblib.load("tfidf_vectorizer.joblib")

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Spam Detector</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 650px; margin: 50px auto; padding: 0 16px; background: #0f172a; color: #f8fafc; }
    textarea { width: 100%; height: 140px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 15px; }
    button { margin-top: 12px; padding: 10px 22px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; font-size: 15px; cursor: pointer; }
    .box { margin-top: 20px; padding: 16px; border-radius: 8px; background: #1e293b; border-left: 5px solid #22c55e; }
    .spam { border-left-color: #ef4444; }
  </style>
</head>
<body>
  <h2>Email / SMS Spam Detector</h2>
  <form method="post">
    <textarea name="message" placeholder="Paste a message to check...">{{ message or "" }}</textarea>
    <br />
    <button type="submit">Check Message</button>
  </form>
  {% if result %}
    <div class="box {% if result == 'SPAM' %}spam{% endif %}">
      <strong>Result:</strong> {{ result }}
      {% if confidence is not none %}
        <div><strong>Confidence:</strong> {{ confidence }}%</div>
      {% endif %}
    </div>
  {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    message = ""
    result = None
    confidence = None
    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if message:
            vec = vectorizer.transform([message])
            pred = int(model.predict(vec)[0])
            result = "SPAM" if pred == 1 else "HAM"
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                confidence = round(float(probs[pred]) * 100, 2)
    return render_template_string(HTML, message=message, result=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
