import pandas as pd
import streamlit as st
from model_utils import clean_text, load_data, load_model, train_and_save

st.set_page_config(page_title="VeriNews | Fake News Detector", page_icon="📰", layout="wide")

# Editorial Newspaper Theme (Crimson & Charcoal on crisp paper)
st.markdown("""
<style>
.block-container { max-width: 1050px; padding-top: 1.8rem; padding-bottom: 2.5rem; }
.masthead {
    background: #18181b;
    border-top: 6px solid #dc2626;
    border-radius: 10px;
    padding: 2rem 2rem 1.7rem 2rem;
    text-align: center;
    color: #fafafa;
    margin-bottom: 1.4rem;
    box-shadow: 0 10px 25px rgba(24,24,27,0.18);
}
.masthead .kicker {
    display: inline-block;
    background: #dc2626;
    color: #fff;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    padding: 4px 12px;
    border-radius: 4px;
    margin-bottom: 0.8rem;
    text-transform: uppercase;
}
.masthead h1 { margin: 0; font-size: 2.25rem; font-weight: 800; font-family: Georgia, serif; }
.masthead p { margin: 0.5rem 0 0 0; color: #d4d4d8; font-size: 1rem; }
.disclaimer-strip {
    background: #fffbeb;
    border: 1px solid #f59e0b;
    border-right: 5px solid #d97706;
    color: #78350f;
    padding: 0.8rem 1.1rem;
    border-radius: 8px;
    font-size: 0.92rem;
    margin-bottom: 1.4rem;
    direction: rtl;
    text-align: right;
}
.verdict-fake {
    background: #fef2f2;
    border: 2px solid #dc2626;
    border-radius: 10px;
    padding: 1.3rem 1.5rem;
    direction: rtl;
    text-align: right;
    margin-top: 1rem;
}
.verdict-real {
    background: #f0fdf4;
    border: 2px solid #16a34a;
    border-radius: 10px;
    padding: 1.3rem 1.5rem;
    direction: rtl;
    text-align: right;
    margin-top: 1rem;
}
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def get_data():
    return load_data()

pipe, metrics = get_model()
df, _, _ = get_data()

st.markdown("""
<div class="masthead">
    <div class="kicker">Fact-Check AI Desk</div>
    <h1>📰 Fake News Detection</h1>
    <p>نظام تحليل الأخبار وتصنيفها إلى حقيقية (Real) أو مضللة (Fake) باستخدام NLP و TF-IDF</p>
</div>
<div class="disclaimer-strip">
    <strong>تنويه مهم:</strong> النتيجة المعروضة هي <strong>تقدير إحصائي من نموذج الذكاء الاصطناعي</strong> اعتماداً على أنماط الكلمات في بيانات التدريب، وليست تأكيداً نهائياً لصحة الخبر أو كذبه.
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔎 فحص خبر", "📊 مقارنة الخوارزميات", "📚 بيانات التدريب"])

with tab1:
    c1, c2, c3 = st.columns(3)
    if c1.button("🚨 تجربة خبر مضلل", use_container_width=True):
        st.session_state["news_input"] = "BREAKING: Secret document proves drinking lemon water cures all diseases in 24 hours!"
    if c2.button("✅ تجربة خبر حقيقي", use_container_width=True):
        st.session_state["news_input"] = "The central bank kept benchmark interest rates unchanged following its scheduled monetary policy meeting."
    if c3.button("🗑️ مسح", use_container_width=True):
        st.session_state["news_input"] = ""

    news_text = st.text_area(
        "أدخل نص الخبر أو العنوان هنا:",
        value=st.session_state.get("news_input", ""),
        height=140,
        placeholder="Paste news headline or article snippet...",
    )
    if st.button("تحليل الخبر الآن", type="primary", use_container_width=True):
        if news_text.strip():
            cleaned = clean_text(news_text)
            proba = pipe.predict_proba([cleaned])[0]
            pred = int(proba[1] >= 0.5)
            conf = proba[1] if pred == 1 else proba[0]
            if pred == 1:
                st.markdown(f"""
                <div class="verdict-fake">
                    <h3 style="color:#b91c1c;margin:0 0 6px 0;">⚠️ خبر محتمل أن يكون مضللاً (Fake News)</h3>
                    <p style="margin:0;color:#3f3f46;">نسبة ثقة النموذج: <strong>{conf:.1%}</strong></p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-real">
                    <h3 style="color:#15803d;margin:0 0 6px 0;">✅ خبر محتمل أن يكون حقيقياً (Real News)</h3>
                    <p style="margin:0;color:#3f3f46;">نسبة ثقة النموذج: <strong>{conf:.1%}</strong></p>
                </div>""", unsafe_allow_html=True)
            st.progress(float(conf))
            st.caption(f"**النص بعد التنظيف:** `{cleaned}`")
        else:
            st.warning("من فضلك أدخل نص الخبر أولاً.")

with tab2:
    st.subheader(f"النموذج النشط: {metrics['algorithm']}")
    comp_df = pd.DataFrame(metrics["comparison"]).drop(columns=["confusion_matrix"])
    st.dataframe(comp_df.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"}), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion Matrix**")
        st.table(pd.DataFrame(metrics["confusion_matrix"], index=["Actual Real", "Actual Fake"], columns=["Pred Real", "Pred Fake"]))
    with col2:
        choice = st.selectbox("تبديل الخوارزمية:", ["Logistic Regression", "Naive Bayes"], index=0 if metrics["algorithm"]=="Logistic Regression" else 1)
        if st.button("إعادة التدريب", use_container_width=True):
            train_and_save(choice)
            st.cache_resource.clear()
            st.rerun()

with tab3:
    st.subheader("عينة من بيانات الأخبار (قبل وبعد التنظيف)")
    st.dataframe(df[["label", "text", "clean_text"]].head(20), use_container_width=True)
