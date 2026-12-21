"""
Flask Web Server & REST API for Email Spam Detection Dashboard.
"""

import os
import pandas as pd
from flask import Flask, jsonify, render_template, request

from generate_dataset import DATA_PATH, generate_dataset
from ml_pipeline import SpamDetectorEngine, parse_uploaded_csv

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

engine = SpamDetectorEngine()
engine.ensure_ready()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify({"ok": True, "data": engine.get_dashboard_state()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    subject = str(payload.get("subject", "")).strip()
    body = str(payload.get("text", "")).strip()
    selected_model = str(payload.get("model", "logistic_regression")).strip()

    full_text = f"{subject}\n{body}".strip() if subject else body
    if not full_text:
        return jsonify({"ok": False, "error": "يرجى إدخال نص الرسالة أولاً."}), 400

    result = engine.predict_email(full_text, selected_model=selected_model)
    return jsonify({"ok": True, "result": result})


@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages", [])
    selected_model = str(payload.get("model", "logistic_regression")).strip()

    if not isinstance(messages, list) or not messages:
        return jsonify({"ok": False, "error": "يرجى إدخال رسالة واحدة على الأقل."}), 400

    results = []
    spam_found = 0
    for msg in messages[:50]:
        txt = str(msg).strip()
        if not txt:
            continue
        pred = engine.predict_email(txt, selected_model=selected_model)
        primary = pred["primary_result"]
        if primary["label"] == "spam":
            spam_found += 1
        results.append(
            {
                "text": txt,
                "label": primary["label"],
                "label_ar": primary["label_ar"],
                "spam_probability": primary["spam_probability"],
                "confidence": primary["confidence"],
                "nb_label": pred["all_models"]["naive_bayes"]["label"],
                "lr_label": pred["all_models"]["logistic_regression"]["label"],
            }
        )

    return jsonify(
        {
            "ok": True,
            "total": len(results),
            "spam_count": spam_found,
            "ham_count": len(results) - spam_found,
            "results": results,
        }
    )


@app.route("/api/dataset", methods=["GET"])
def api_dataset():
    label_filter = request.args.get("label", "all")
    lang_filter = request.args.get("lang", "all")
    search = request.args.get("q", "")
    limit = min(max(int(request.args.get("limit", 40)), 5), 200)

    rows = engine.get_samples(
        label_filter=label_filter,
        lang_filter=lang_filter,
        search=search,
        limit=limit,
    )
    return jsonify({"ok": True, "rows": rows, "count": len(rows)})


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    payload = request.get_json(silent=True) or {}
    test_split_pct = float(payload.get("test_split", 20))
    nb_alpha = float(payload.get("nb_alpha", 0.5))
    lr_c = float(payload.get("lr_c", 2.0))
    reset_default = bool(payload.get("reset_default", False))

    test_size = min(max(test_split_pct / 100.0, 0.1), 0.4)
    nb_alpha = min(max(nb_alpha, 0.01), 10.0)
    lr_c = min(max(lr_c, 0.05), 20.0)

    if reset_default:
        if not os.path.exists(DATA_PATH):
            generate_dataset()
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
        dataset_name = "Built-in Bilingual Spam/Ham Dataset"
    else:
        df = engine.df
        dataset_name = engine.dataset_summary.get("dataset_name", "Active Dataset")

    state = engine.train_and_evaluate(
        df=df,
        test_size=test_size,
        nb_alpha=nb_alpha,
        lr_c=lr_c,
        dataset_name=dataset_name,
    )
    return jsonify({"ok": True, "data": state})


@app.route("/api/upload-dataset", methods=["POST"])
def api_upload_dataset():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "لم يتم إرفاق أي ملف CSV."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"ok": False, "error": "اسم الملف غير صالح."}), 400

    try:
        raw_bytes = file.read()
        df = parse_uploaded_csv(raw_bytes)
        state = engine.train_and_evaluate(
            df=df,
            dataset_name=f"Uploaded: {file.filename}",
        )
        return jsonify({"ok": True, "data": state})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Email Spam Detection Web App running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
