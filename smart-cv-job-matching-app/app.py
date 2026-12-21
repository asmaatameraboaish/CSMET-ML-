import pandas as pd
import streamlit as st
from matcher import rank_candidates

st.set_page_config(page_title="TalentMatch AI | Smart CV-Job Matching", page_icon="🎯", layout="wide")

# Modern Corporate SaaS Theme (Emerald Teal & Deep Slate)
st.markdown("""
<style>
.block-container { max-width: 1120px; padding-top: 1.8rem; padding-bottom: 2.5rem; }
.saas-hero {
    background: linear-gradient(125deg, #064e3b 0%, #0f766e 60%, #14b8a6 100%);
    border-radius: 18px;
    padding: 2.2rem 2.2rem;
    color: #ffffff;
    margin-bottom: 1.6rem;
    box-shadow: 0 14px 30px rgba(15, 118, 110, 0.22);
    direction: rtl;
    text-align: right;
}
.saas-hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; }
.saas-hero p { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1.02rem; }
.cand-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-right: 5px solid #0d9488;
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    direction: rtl;
    text-align: right;
}
.cand-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; }
.cand-name { font-size: 1.2rem; font-weight: 800; color: #0f172a; margin: 0; }
.score-pill {
    background: #ccfbf1;
    color: #115e59;
    font-weight: 800;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.9rem;
}
.meta-text { color: #475569; font-size: 0.9rem; margin: 0 0 0.5rem 0; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="saas-hero">
    <h1>🎯 Smart CV–Job Matching</h1>
    <p>نظام ذكي لمطابقة السير الذاتية بالوصف الوظيفي وترتيب المرشحين باستخدام Cosine Similarity و TF-IDF</p>
</div>
""", unsafe_allow_html=True)

default_jd = (
    "We are hiring a Data Analyst proficient in Python, SQL, Power BI, Excel, "
    "data cleaning, statistics, and KPI dashboard reporting."
)

tab1, tab2 = st.tabs(["🏆 ترتيب المرشحين للوظيفة", "➕ فحص سيرة ذاتية مخصصة"])

with tab1:
    col_l, col_r = st.columns([2, 1])
    with col_l:
        job_desc = st.text_area("الوصف الوظيفي (Job Description):", value=default_jd, height=110)
    with col_r:
        k_val = st.slider("قيمة K لحساب Precision@K و NDCG@K:", min_value=1, max_value=6, value=3)

    df = pd.read_csv("candidates.csv")
    if st.button("🚀 تحليل وترتيب المرشحين", type="primary", use_container_width=True):
        ranked, eval_metrics = rank_candidates(job_desc, df, k=k_val)

        if eval_metrics:
            m1, m2, m3 = st.columns(3)
            keys = list(eval_metrics.keys())
            m1.metric(keys[0], f"{eval_metrics[keys[0]]:.2%}")
            m2.metric(keys[1], f"{eval_metrics[keys[1]]:.2%}")
            m3.metric(keys[2], f"{eval_metrics[keys[2]]:.2%}")

        st.markdown("### نتائج ترتيب المتقدمين")
        for idx, row in ranked.iterrows():
            st.markdown(f"""
            <div class="cand-card">
                <div class="cand-header">
                    <p class="cand-name">#{idx+1} — {row['name']} ({row['role_title']})</p>
                    <span class="score-pill">{row['match_percent']:.1f}% تطابق</span>
                </div>
                <p class="meta-text">🎓 {row['education']} &nbsp;|&nbsp; 💼 {row['experience_years']} سنوات خبرة</p>
                <p class="meta-text"><strong>✅ مهارات متطابقة:</strong> {row['matched_skills']} &nbsp;|&nbsp; <strong>⚠️ مهارات ناقصة:</strong> {row['missing_skills']}</p>
            </div>
            """, unsafe_allow_html=True)
            st.progress(min(float(row["cosine_score"]), 1.0))

with tab2:
    st.markdown("### قارن سيرتك الذاتية مباشرة بوصف وظيفي")
    c_jd = st.text_area("الصق الوصف الوظيفي:", value=default_jd, height=100, key="custom_jd")
    c_cv = st.text_area("الصق نص السيرة الذاتية (المهارات والخبرات):", height=140,
                        placeholder="مثال: Data Analyst skilled in Python, SQL, Power BI, Excel, and statistics...")
    if st.button("احسب نسبة التطابق", type="primary", use_container_width=True):
        if c_jd.strip() and c_cv.strip():
            single_df = pd.DataFrame([{
                "candidate_id": "CUSTOM",
                "name": "مرشح مخصص",
                "role_title": "",
                "skills": c_cv,
                "summary": c_cv,
                "experience_years": "-",
                "education": "-",
            }])
            res_df, _ = rank_candidates(c_jd, single_df, k=1)
            row = res_df.iloc[0]
            st.success(f"### نسبة التطابق (Cosine Similarity): **{row['match_percent']:.1f}%**")
            st.progress(min(float(row["cosine_score"]), 1.0))
            st.write(f"**✅ مهارات متطابقة:** {row['matched_skills']}")
            st.write(f"**⚠️ مهارات ناقصة مقترحة:** {row['missing_skills']}")
        else:
            st.warning("من فضلك أدخل الوصف الوظيفي ونص السيرة الذاتية.")
