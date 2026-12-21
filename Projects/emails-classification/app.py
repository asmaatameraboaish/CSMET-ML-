import os

import joblib
import pandas as pd
import streamlit as st

from preprocess import email_to_text

st.set_page_config(page_title="Scam / Ham Email Classifier", layout="centered")

EXAMPLES = {
    "Phishing": ("Security alert: your account will be suspended",
                 "Dear customer, we detected unusual sign-in activity on your account. "
                 "Verify your identity within 24 hours at http://secure-account-verify.top/login "
                 "or your account will be permanently closed. Please confirm your password and card number."),
    "Lottery": ("Congratulations! You have won $850,000",
                "Your email address was selected in our international lottery. To claim your prize, "
                "send your full name, address, phone number and a processing fee of $250. "
                "Contact our claims agent immediately."),
    "Normal work email": ("Re: budget meeting on Tuesday",
                          "Hi Sara, thanks for sending the revised budget. I moved the review to Tuesday "
                          "at 10:00 in room 3B. Could you bring the vendor invoices for Q3? Thanks, Omar"),
}

@st.cache_resource
def load_bundle():
    return joblib.load(os.path.join(os.path.dirname(__file__), "model", "model.joblib"))

bundle = load_bundle()
model = bundle["pipeline"]
metrics = bundle.get("metrics", {})


def predict(subject: str, body: str, threshold: float):
    proba = float(model.predict_proba([email_to_text(subject, body)])[0][1])
    label = "SCAM" if proba >= threshold else "HAM"
    return label, proba


st.title("Scam / Ham Email Classifier")
st.caption(f"TF-IDF (word + char n-grams) + calibrated Linear SVM · {metrics.get('accuracy', 0) * 100:.2f}% accuracy on held-out emails")

with st.sidebar:
    st.subheader("Model")
    st.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
    st.metric("F1 (spam)", f"{metrics.get('f1', 0) * 100:.2f}%")
    st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
    st.caption(f"Trained on {metrics.get('dataset_size', 0):,} emails · tested on {metrics.get('test_size', 0):,}")
    threshold = st.slider("Flag as scam above", 0.05, 0.95, 0.50, 0.05)

tab_email, tab_batch = st.tabs(["Single email", "Batch CSV"])

with tab_email:
    pick = st.selectbox("Try an example", ["(write my own)"] + list(EXAMPLES))
    if pick in EXAMPLES:
        default_subject, default_body = EXAMPLES[pick]
    else:
        default_subject, default_body = "", ""

    subject = st.text_input("Subject", value=default_subject)
    body = st.text_area("Body", value=default_body, height=260)

    if st.button("Check email", type="primary"):
        if not (subject.strip() or body.strip()):
            st.warning("Paste a subject or a body first.")
        else:
            label, proba = predict(subject, body, threshold)
            if label == "SCAM":
                st.error(f"**{label}** · {proba * 100:.1f}% scam probability")
            else:
                st.success(f"**{label}** · {(1 - proba) * 100:.1f}% ham probability")
            st.progress(min(max(proba, 0.0), 1.0), text=f"scam score {proba:.3f}")

with tab_batch:
    st.write("Upload a CSV with a `text` column, or `subject` and `body` columns.")
    file = st.file_uploader("CSV file", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        if "text" in df.columns:
            texts = df["text"].astype(str).map(email_to_text)
        elif {"subject", "body"} <= set(df.columns):
            texts = [email_to_text(s, b) for s, b in zip(df["subject"].astype(str), df["body"].astype(str))]
        else:
            st.error("CSV needs a `text` column, or both `subject` and `body`.")
            texts = None
        if texts is not None:
            scores = model.predict_proba(list(texts))[:, 1]
            out = df.copy()
            out["scam_score"] = scores.round(4)
            out["prediction"] = ["SCAM" if s >= threshold else "HAM" for s in scores]
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
            st.caption(f"{int((out['prediction'] == 'SCAM').sum())} of {len(out)} flagged as scam")
