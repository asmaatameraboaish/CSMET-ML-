import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "sms.tsv"
st.set_page_config(page_title="Spam Detection", page_icon="📩")


@st.cache_resource(show_spinner="جاري تحميل الداتا وتدريب الموديل...")
def train():
    df = pd.read_csv(URL, sep="\t", header=None, names=["label", "text"]).drop_duplicates()
    df["y"] = (df["label"] == "spam").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["y"], test_size=0.2, random_state=42, stratify=df["y"])
    model = make_pipeline(TfidfVectorizer(stop_words="english"), MultinomialNB(alpha=0.1))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1-score": f1_score(y_te, pred),
    }
    return model, metrics


model, metrics = train()

st.title("📩 اكتشاف الرسائل المزعجة")
st.caption("اكتب رسالة (بالإنجليزي) والموديل هيقولك Spam ولا Ham. النتيجة تقدير من الموديل مش تأكيد.")

examples = {
    "اختار مثال...": "",
    "Spam": "Congratulations! You won a FREE prize. Call now to claim your cash!!!",
    "Ham": "Hey, are we still meeting for lunch tomorrow?",
}
choice = st.selectbox("أمثلة جاهزة", list(examples))
text = st.text_area("نص الرسالة", value=examples[choice], height=150)

if st.button("صنّف الرسالة", type="primary"):
    if not text.strip():
        st.warning("اكتب رسالة الأول.")
    else:
        p_spam = model.predict_proba([text])[0][1]
        if p_spam >= 0.5:
            st.error(f"🚫 Spam (رسالة مزعجة) — احتمال {p_spam:.0%}")
        else:
            st.success(f"✅ Ham (رسالة عادية) — احتمال Spam {p_spam:.0%}")
        st.progress(float(p_spam))

with st.expander("أداء الموديل على بيانات الاختبار"):
    cols = st.columns(4)
    for c, (k, v) in zip(cols, metrics.items()):
        c.metric(k, f"{v:.1%}")