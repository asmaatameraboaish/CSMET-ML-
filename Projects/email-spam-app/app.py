import pandas as pd
import streamlit as st

from model_utils import AVAILABLE_MODELS, clean_text, load_data, load_model, train_and_save

st.set_page_config(
    page_title="Email Spam Detection Pro",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for a sleek, modern UI
st.markdown(
    """
    <style>
    /* Global layout */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1100px;
    }
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        padding: 2.2rem 2rem;
        border-radius: 18px;
        color: #ffffff;
        text-align: center;
        margin-bottom: 1.8rem;
        box-shadow: 0 12px 28px rgba(2, 132, 199, 0.22);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        margin: 0.55rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.9;
    }
    /* Result cards */
    .result-card-spam {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 1.5px solid #ef4444;
        border-right: 6px solid #dc2626;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
        direction: rtl;
        text-align: right;
    }
    .result-card-ham {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1.5px solid #22c55e;
        border-right: 6px solid #16a34a;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
        direction: rtl;
        text-align: right;
    }
    .result-title-spam {
        color: #b91c1c;
        font-size: 1.45rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
    }
    .result-title-ham {
        color: #15803d;
        font-size: 1.45rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
    }
    .result-sub {
        color: #334155;
        font-size: 1rem;
        margin: 0;
    }
    .clean-box {
        background: #f8fafc;
        border: 1px dashed #cbd5e1;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-top: 0.75rem;
        font-size: 0.92rem;
        color: #475569;
    }
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        justify-content: center;
        background-color: #f1f5f9;
        padding: 6px;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    /* Buttons */
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
        transition: all 0.2s ease;
    }
    /* Hide default Streamlit footer */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    return load_data()


pipe, metrics = get_model()
df, _, _ = get_data()

# Modern Hero Header (no metrics or model subtitle at the top)
st.markdown(
    """
    <div class="hero-banner">
        <h1>🛡️ Email Spam Detection</h1>
        <p>اكتشاف وتصنيف الرسائل المزعجة (Spam) والطبيعية (Ham) بالذكاء الاصطناعي</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 فحص رسالة",
    "📂 تصنيف ملف CSV",
    "🏆 مقارنة النماذج",
    "🧹 معاينة التنظيف",
])


def show_result(text: str):
    cleaned = clean_text(text)
    proba = pipe.predict_proba([cleaned])[0]
    pred = int(proba[1] >= 0.5)
    conf = proba[1] if pred == 1 else proba[0]

    if pred == 1:
        st.markdown(
            f"""
            <div class="result-card-spam">
                <p class="result-title-spam">🚨 Spam — رسالة مزعجة</p>
                <p class="result-sub">نسبة الثقة: <strong>{conf:.1%}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card-ham">
                <p class="result-title-ham">✅ Ham — رسالة طبيعية</p>
                <p class="result-sub">نسبة الثقة: <strong>{conf:.1%}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(float(conf))
    st.markdown(
        f'<div class="clean-box"><strong>النص بعد التنظيف:</strong> <code>{cleaned or "(فارغ بعد التنظيف)"}</code></div>',
        unsafe_allow_html=True,
    )


with tab1:
    st.markdown("### اختبر أي رسالة فوراً")
    sample_spam = "Congratulations! You won a $1,000 Walmart gift card. Click here to claim now!"
    sample_ham = "Hey, are we still meeting for lunch today at 1 pm?"

    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        if st.button("📩 تجربة رسالة Spam", use_container_width=True):
            st.session_state["email_input"] = sample_spam
    with col_b:
        if st.button("💬 تجربة رسالة Ham", use_container_width=True):
            st.session_state["email_input"] = sample_ham
    with col_c:
        if st.button("🗑️ مسح النص", use_container_width=True):
            st.session_state["email_input"] = ""

    user_text = st.text_area(
        "اكتب أو الصق نص الرسالة هنا:",
        value=st.session_state.get("email_input", ""),
        height=140,
        placeholder="مثال: Congratulations! You won a free prize... أو أي رسالة طبيعية",
    )

    if st.button("🔍 فحص الرسالة الآن", type="primary", use_container_width=True):
        if user_text.strip():
            show_result(user_text)
        else:
            st.warning("من فضلك اكتب رسالة أولاً.")

with tab2:
    st.markdown("### تصنيف مجموعة رسائل من ملف CSV")
    st.write("ارفع ملف CSV يحتوي على عمود باسم `message` وسيتم تصنيف كل الرسائل تلقائياً.")
    uploaded = st.file_uploader("اختر ملف CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        if "message" not in batch_df.columns:
            st.error("يجب أن يحتوي الملف على عمود باسم `message`.")
        else:
            cleaned = batch_df["message"].apply(clean_text)
            probs = pipe.predict_proba(cleaned)[:, 1]
            preds = (probs >= 0.5).astype(int)
            batch_df["cleaned_message"] = cleaned
            batch_df["prediction"] = ["Spam" if p == 1 else "Ham" for p in preds]
            batch_df["spam_probability_%"] = (probs * 100).round(2)

            s1, s2, s3 = st.columns(3)
            s1.metric("إجمالي الرسائل", len(batch_df))
            s2.metric("رسائل Spam", int((preds == 1).sum()))
            s3.metric("رسائل Ham", int((preds == 0).sum()))

            st.dataframe(batch_df, use_container_width=True)
            st.download_button(
                "⬇️ تحميل النتائج (CSV)",
                batch_df.to_csv(index=False).encode("utf-8"),
                file_name="spam_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

with tab3:
    st.markdown("### مقارنة الخوارزميات وإعدادات النموذج")
    comp_df = pd.DataFrame(metrics["comparison"]).drop(columns=["confusion_matrix"])
    st.dataframe(
        comp_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}",
        }),
        use_container_width=True,
    )
    st.success(f"🏆 أفضل نموذج حالياً بناءً على F1-score و Accuracy: **{metrics['best_model']}**")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion Matrix للنموذج النشط**")
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual Ham", "Actual Spam"],
            columns=["Pred Ham", "Pred Spam"],
        )
        st.table(cm_df)
    with col2:
        st.markdown("**تغيير الخوارزمية وإعادة التدريب**")
        algo = st.selectbox(
            "اختر الخوارزمية:",
            AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(metrics["algorithm"]),
        )
        if st.button("🔄 إعادة التدريب", use_container_width=True):
            train_and_save(algo=algo)
            st.cache_resource.clear()
            st.rerun()

with tab4:
    st.markdown("### معاينة تنظيف النصوص (قبل وبعد)")
    st.write("يتم إزالة: الروابط، عناوين الإيميل، علامات الترقيم، الأرقام، حروف الجر، وكلمات التوقف (العربية والإنجليزية).")
    st.dataframe(df[["label", "message", "clean_message"]].head(20), use_container_width=True)
