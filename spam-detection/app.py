from pathlib import Path

import joblib
import streamlit as st

from spam_detection import clean_text  # ! Required: the saved model uses this function


@st.cache_resource  # * Load the model only once
def load_model():
    return joblib.load(Path(__file__).parent / "spam_model.joblib")


st.set_page_config(page_title="Spam Detector", page_icon="📩")
st.title("📩 Spam Detector")
st.write("Type an English message and check if it is spam.")

model = load_model()
message = st.text_area("Message", height=150, placeholder="Congratulations! You have won a free prize...")

if st.button("Check", type="primary"):
    # ? No known words: show a warning instead of a misleading result
    if model.named_steps["tfidf"].transform([message]).nnz == 0:
        st.warning("Please write a message with English words the model knows.")
    else:
        spam_probability = model.predict_proba([message])[0][1]
        if model.predict([message])[0] == 1:
            st.error("🚨 SPAM")
        else:
            st.success("✅ HAM (not spam)")
        st.progress(float(spam_probability), text=f"Spam probability: {spam_probability:.1%}")
