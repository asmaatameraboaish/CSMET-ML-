import streamlit as st
import pandas as pd
from engine import Recommender

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(160deg,#1b1030 0%,#2a1747 55%,#3a1d4f 100%); color:#f5ecff;}
[data-testid="stSidebar"] {background:#150b27;}
h1,h2,h3 {color:#ffcf5c !important;}
.hero {padding:10px 0 4px 0;}
.hero h1 {font-size:2.6rem; margin:0;}
.hero p {color:#cdb8ee; margin:0;}
.card {background:rgba(255,255,255,0.07); border:1px solid rgba(255,207,92,0.25);
       border-radius:16px; padding:16px 18px; margin-bottom:14px;}
.card h4 {margin:0 0 4px 0; color:#fff; font-size:1.15rem;}
.meta {color:#cdb8ee; font-size:0.85rem; margin-bottom:8px;}
.chip {display:inline-block; background:#ffcf5c; color:#2a1747; border-radius:20px;
       padding:2px 10px; font-size:0.75rem; font-weight:700; margin-right:6px;}
.match {float:right; background:#2dd4bf; color:#0b2b27; border-radius:12px;
        padding:3px 12px; font-weight:800;}
.why {color:#e6d7ff; font-size:0.85rem; margin-top:8px;}
.bar {height:6px; border-radius:4px; background:rgba(255,255,255,0.12); margin-top:10px;}
.bar > div {height:6px; border-radius:4px; background:linear-gradient(90deg,#ffcf5c,#2dd4bf);}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return Recommender()

model = get_model()
df = model.df
all_genres = sorted({g for gl in df["genre_list"] for g in gl})

st.markdown('<div class="hero"><h1>🎬 CineMatch</h1><p>Pick movies you love and get personalised suggestions, with the reason behind each one.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Your taste")
    liked = st.multiselect("Movies you like", df["title"].tolist(), default=["The Dark Knight", "Inception"])
    k = st.slider("How many suggestions", 3, 15, 8)
    genres = st.multiselect("Only these genres (optional)", all_genres)
    min_rating = st.slider("Minimum rating", 0.0, 9.0, 7.0, 0.1)

tab1, tab2, tab3 = st.tabs(["Recommendations", "Browse movies", "Model evaluation"])

with tab1:
    if not liked:
        st.info("Choose at least one movie from the sidebar.")
    else:
        rec = model.recommend(liked, k=k, genres=genres, min_rating=min_rating)
        if rec.empty:
            st.warning("No movies match these filters. Try lowering the minimum rating.")
        else:
            left, right = st.columns([3, 2])
            with left:
                for _, r in rec.iterrows():
                    pct = int(round(min(max(r["score"], 0), 1) * 100))
                    chips = "".join(f'<span class="chip">{g}</span>' for g in r["genre_list"])
                    st.markdown(
                        f'<div class="card"><span class="match">{pct}%</span>'
                        f'<h4>{r["title"]}</h4>'
                        f'<div class="meta">{r["year"]} &nbsp;•&nbsp; ⭐ {r["rating"]}</div>'
                        f'{chips}'
                        f'<div class="why"><b>Why:</b> {r["why"]}</div>'
                        f'<div class="bar"><div style="width:{pct}%"></div></div></div>',
                        unsafe_allow_html=True)
            with right:
                st.subheader("Match scores")
                chart = rec.set_index("title")[["score"]].rename(columns={"score": "match"})
                st.bar_chart(chart)

with tab2:
    st.subheader("All movies")
    show = df[["title", "year", "genres", "rating"]].sort_values("rating", ascending=False)
    st.dataframe(show, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Precision@K")
    st.write("For every movie we take its top K most similar movies. A suggestion counts as relevant if it shares at least two genres with it (or its only genre).")
    c1, c2, c3 = st.columns(3)
    for col, kk in zip((c1, c2, c3), (3, 5, 10)):
        col.metric(f"Precision@{kk}", f"{model.precision_at_k(kk) * 100:.1f}%")
    st.caption("The model is content-based: TF-IDF on genres and themes, then cosine similarity. Results are suggestions, not guarantees.")
