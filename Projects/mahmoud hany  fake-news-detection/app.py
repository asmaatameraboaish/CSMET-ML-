"""
Fake News Detection - Streamlit app (Arabic interface, right to left).

The app loads the model and the TF-IDF vectoriser that train.py saved, takes a news
item from the user, and shows the predicted class with the model's confidence.

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MIN_WORDS = 3

st.set_page_config(page_title="كاشف الأخبار المضللة", page_icon="📰", layout="centered")

RTL_CSS = """
<style>
    html, body, .stApp, [class*="css"] {
        font-family: "Segoe UI", Tahoma, "Noto Sans Arabic", "Arial", sans-serif;
    }
    .stApp { direction: rtl; }
    .block-container { max-width: 800px; padding-top: 2.2rem; }
    h1, h2, h3, h4, h5, p, span, label, div { text-align: right; }
    .stTextArea textarea {
        direction: rtl;
        text-align: right;
        font-size: 1.05rem;
        line-height: 1.9;
        font-family: "Segoe UI", Tahoma, "Noto Sans Arabic", "Arial", sans-serif;
    }
    .stButton button { width: 100%; border-radius: 10px; font-weight: 600; }
    .result-card {
        border-radius: 14px;
        padding: 22px 24px;
        margin: 18px 0 10px 0;
        color: #ffffff;
        text-align: right;
    }
    .result-title { font-size: 1.5rem; font-weight: 700; margin-bottom: 6px; }
    .result-sub { font-size: 1rem; opacity: 0.95; }
    .small-note { color: #6b7280; font-size: 0.85rem; text-align: right; }
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the trained model, the vectoriser and the model metadata once."""
    model_path = MODELS_DIR / "model.joblib"
    vectorizer_path = MODELS_DIR / "vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None, {}
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    info = {}
    info_path = MODELS_DIR / "model_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    return model, vectorizer, info


@st.cache_data(show_spinner=False)
def load_examples():
    """Two real examples taken from the bundled sample, one fake and one real."""
    path = DATA_DIR / "sample_news.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    examples = {}
    for label, key in ((1, "fake"), (0, "real")):
        rows = df[df["label"] == label]
        if len(rows):
            row = rows.iloc[0]
            text = f"{row['title']}. {row['text']}"
            examples[key] = text[:700].strip()
    return examples


def top_influential_words(model, vectorizer, cleaned_text, limit=8):
    """Words in this specific text that moved the decision the most.

    Only Logistic Regression exposes coefficients we can read this way.
    """
    if not hasattr(model, "coef_"):
        return [], []
    matrix = vectorizer.transform([cleaned_text])
    names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    contributions = []
    for col, value in zip(matrix.tocoo().col, matrix.tocoo().data):
        contributions.append((names[col], float(value * coefs[col])))
    towards_fake = sorted([c for c in contributions if c[1] > 0], key=lambda i: i[1], reverse=True)[:limit]
    towards_real = sorted([c for c in contributions if c[1] < 0], key=lambda i: i[1])[:limit]
    return towards_fake, towards_real


def analyze(text, model, vectorizer):
    """Run the model on one news item and collect everything the page shows."""
    cleaned = clean_text(text)
    if len(cleaned.split()) < MIN_WORDS:
        return None
    matrix = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(matrix)[0]
    fake_probability = float(probabilities[1])
    is_fake = fake_probability >= 0.5
    confidence = fake_probability if is_fake else 1.0 - fake_probability
    towards_fake, towards_real = top_influential_words(model, vectorizer, cleaned)
    return {
        "is_fake": is_fake,
        "fake_probability": fake_probability,
        "real_probability": 1.0 - fake_probability,
        "confidence": confidence,
        "towards_fake": towards_fake,
        "towards_real": towards_real,
        "words": len(cleaned.split()),
    }


def set_example(text):
    st.session_state["news_text"] = text
    st.session_state["result"] = None


def pct(value):
    """Format a probability as a percentage that reads correctly in Arabic (RTL)."""
    return f"\u200e{value * 100:.1f}%"


def render_result(result):
    if result["is_fake"]:
        title = "الخبر يبدو مضللًا"
        subtitle = "الموديل يصنّف هذا النص كخبر مضلل أو غير موثوق."
        color = "#b02a37"
    else:
        title = "الخبر يبدو حقيقيًا"
        subtitle = "الموديل يصنّف هذا النص كخبر من مصدر صحفي حقيقي."
        color = "#146c43"

    st.markdown(
        f"""
        <div class="result-card" style="background-color:{color};">
            <div class="result-title">{title}</div>
            <div class="result-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(f"**درجة الثقة في هذا التصنيف: {pct(result['confidence'])}**")
    st.progress(result["confidence"])
    st.caption(f"احتمال أن يكون الخبر مضللًا: {pct(result['fake_probability'])}")
    st.caption(f"احتمال أن يكون الخبر حقيقيًا: {pct(result['real_probability'])}")
    st.caption(f"عدد الكلمات التي حللها الموديل: {result['words']}")

    with st.expander("الكلمات التي أثّرت في القرار"):
        if result["towards_fake"]:
            st.write("**كلمات دفعت التصنيف ناحية (مضلل):**")
            st.write(" ، ".join(f"{word} ({value:+.3f})" for word, value in result["towards_fake"]))
            st.write("**كلمات دفعت التصنيف ناحية (حقيقي):**")
            st.write(" ، ".join(f"{word} ({value:+.3f})" for word, value in result["towards_real"]))
        else:
            st.write("هذا الموديل لا يوفّر تحليلًا للكلمات المؤثرة.")

    st.info(
        "هذه النتيجة تقدير إحصائي من الموديل بناءً على الأنماط التي تعلّمها من بيانات "
        "التدريب، وليست تأكيدًا على أن الخبر صحيح أو كاذب. الموديل لا يتحقق من الوقائع "
        "ولا يبحث عن المصدر الأصلي، لذلك راجع المصدر دائمًا قبل أن تعتمد على الخبر أو تنشره."
    )


def render_sidebar(info):
    with st.sidebar:
        st.header("عن الموديل")
        if info:
            st.write(f"**الخوارزمية:** {info.get('model_name', 'غير معروف')}")
            st.write(f"**البيانات:** {info.get('dataset', 'غير معروف')}")
            st.write(f"**عدد المقالات:** {info.get('rows_used', 0):,}")
            metrics = info.get("metrics", {})
            if metrics:
                st.write("**النتائج على بيانات الاختبار:**")
                st.write(f"الدقة (Accuracy): {pct(metrics.get('accuracy', 0))}")
                st.write(f"الإحكام (Precision): {pct(metrics.get('precision', 0))}")
                st.write(f"الاستدعاء (Recall): {pct(metrics.get('recall', 0))}")
                st.write(f"F1-score: {pct(metrics.get('f1', 0))}")
        st.divider()
        st.caption(
            "المشروع: كشف الأخبار المضللة باستخدام معالجة اللغة الطبيعية و TF-IDF "
            "مع Logistic Regression و Naive Bayes."
        )


def main():
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    model, vectorizer, info = load_artifacts()

    st.title("كاشف الأخبار المضللة")
    st.write(
        "الصق نص خبر (عنوان أو عنوان ومحتوى) واضغط زر التحليل، وسيخبرك الموديل "
        "هل النص أقرب إلى الأخبار الحقيقية أم إلى الأخبار المضللة، مع درجة الثقة."
    )

    if model is None:
        st.error(
            "لم يتم العثور على الموديل المدرّب داخل مجلد models. "
            "شغّل الأمر التالي أولًا:  python train.py"
        )
        st.stop()

    render_sidebar(info)

    examples = load_examples()
    if examples:
        col_fake, col_real = st.columns(2)
        with col_fake:
            if "fake" in examples:
                st.button("جرّب مثال خبر مضلل", on_click=set_example, args=(examples["fake"],))
        with col_real:
            if "real" in examples:
                st.button("جرّب مثال خبر حقيقي", on_click=set_example, args=(examples["real"],))

    text = st.text_area(
        "نص الخبر",
        key="news_text",
        height=240,
        placeholder="الصق هنا نص الخبر الذي تريد تحليله ...",
    )

    if st.button("تحليل الخبر", type="primary"):
        if not text or not text.strip():
            st.session_state["result"] = None
            st.warning("اكتب نص الخبر الأول.")
        elif len(clean_text(text).split()) < MIN_WORDS:
            st.session_state["result"] = None
            st.warning(
                f"النص قصير جدًا. اكتب {MIN_WORDS} كلمات على الأقل حتى يستطيع الموديل التحليل."
            )
        else:
            st.session_state["result"] = analyze(text, model, vectorizer)

    result = st.session_state.get("result")
    if result:
        render_result(result)
    else:
        st.caption(
            "ملاحظة: الموديل مدرّب على نصوص إنجليزية، لذلك النتائج تكون أدق مع الأخبار "
            "الإنجليزية. النص العربي سيمر عبر نفس خطوات التنظيف لكن دقته محدودة."
        )


if __name__ == "__main__":
    main()
