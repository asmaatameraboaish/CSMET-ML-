cd"""الواجهة:  streamlit run app.py"""
import joblib
import streamlit as st
import utils  # noqa: F401  (مطلوب لتحميل الموديل)

st.set_page_config(page_title="Fake News Detection", page_icon="📰")
st.title("📰 Fake News Detection")
st.write("Paste a news article (in English) and the model will classify it as **Real** or **Fake**.")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()
text = st.text_area("News text", height=220, placeholder="Paste the news article here...")

if st.button("Classify"):
    if len(text.split()) < 10:
        st.warning("Please enter a longer text (at least 10 words).")
    else:
        proba = model.predict_proba([text])[0]
        fake_p, real_p = proba[0], proba[1]
        if real_p >= 0.5:
            st.success(f"Expected classification: REAL  ({real_p*100:.1f}%)")
        else:
            st.error(f"Expected classification: FAKE  ({fake_p*100:.1f}%)")
        st.progress(float(real_p), text=f"Real probability: {real_p*100:.1f}%")
        st.info("⚠️ This is the model's estimate based on its training data. "
                "It is NOT a confirmation of whether the news is true.")
