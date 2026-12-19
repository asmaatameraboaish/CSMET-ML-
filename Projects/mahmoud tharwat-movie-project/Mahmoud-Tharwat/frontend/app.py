import requests
import streamlit as st

API = "http://127.0.0.1:8000"

TEXTS = {
    "ar": {
        "dir": "rtl",
        "align": "right",
        "brand": "MOVIFLIX",
        "tagline": "نظام ترشيح أفلام ذكي — Hybrid | Content-Based | Collaborative",
        "mode_label": "خوارزمية الترشيح",
        "user_id": "رقم المستخدم (User ID)",
        "api_warning": "شغّل FastAPI أولًا من التيرمينال.",
        "api_info": "بعد تشغيل FastAPI في التيرمينال الأول، أعد تحميل الصفحة.",
        "compare_title": "📊 مقارنة أداء النماذج (Precision@5 / Recall@5)",
        "model_col": "النموذج",
        "rate_expander": "⭐ أضف أو عدّل تقييمك لفيلم",
        "choose_movie": "اختر الفيلم",
        "rating_slider": "التقييم",
        "save_rating": "حفظ التقييم",
        "saved_msg": "تم حفظ التقييم وتحديث الترشيحات!",
        "hero_badge": "الأكثر توافقًا لك",
        "tab_personal": "🔥 مقترح لك",
        "tab_similar": "🔍 أفلام مشابهة",
        "tab_genre": "🎭 تصفح بالنوع",
        "pick_genre": "اختر نوع الفيلم",
        "pick_similar": "اختر فيلمًا لنقترح لك ما يشبهه",
        "reason_prefix": "ليه رشحناهولك",
        "match_label": "توافق",
        "rating_label": "تقييم",
    },
    "en": {
        "dir": "ltr",
        "align": "left",
        "brand": "MOVIFLIX",
        "tagline": "Smart Movie Recommender — Hybrid | Content-Based | Collaborative",
        "mode_label": "Recommendation Mode",
        "user_id": "User ID",
        "api_warning": "Start FastAPI in the first terminal first.",
        "api_info": "Once FastAPI is running in the first terminal, reload the page.",
        "compare_title": "📊 Model Performance Comparison (Precision@5 / Recall@5)",
        "model_col": "Model",
        "rate_expander": "⭐ Add or update a movie rating",
        "choose_movie": "Choose a movie",
        "rating_slider": "Rating",
        "save_rating": "Save Rating",
        "saved_msg": "Rating saved and recommendations updated!",
        "hero_badge": "Top Match For You",
        "tab_personal": "🔥 For You",
        "tab_similar": "🔍 Similar Movies",
        "tab_genre": "🎭 By Genre",
        "pick_genre": "Select a genre",
        "pick_similar": "Pick a movie to find similar ones",
        "reason_prefix": "Why recommended",
        "match_label": "Match",
        "rating_label": "Rating",
    },
}

st.set_page_config(page_title="MOVIFLIX | Movie Recommender", layout="wide")

lang_choice = st.sidebar.selectbox(
    "اللغة / Language",
    options=["ar", "en"],
    format_func=lambda code: "العربية" if code == "ar" else "English",
    index=0,
)
t = TEXTS[lang_choice]

mode_choice = st.sidebar.selectbox(
    t["mode_label"],
    options=["hybrid", "content", "collaborative"],
    format_func=lambda m: {
        "hybrid": "Hybrid (هجين)",
        "content": "Content-Based (المحتوى)",
        "collaborative": "Collaborative (التعاوني)",
    }[m]
    if lang_choice == "ar"
    else {
        "hybrid": "Hybrid",
        "content": "Content-Based",
        "collaborative": "Collaborative",
    }[m],
)

user_id = st.sidebar.number_input(t["user_id"], min_value=1, max_value=1000, value=1)

# --- Netflix Dark Theme CSS ---
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: #141414;
            color: #ffffff;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0b0b0b;
            border-right: 1px solid #262626;
        }}
        .nf-header {{
            direction: {t['dir']};
            text-align: {t['align']};
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 0 18px 0;
            border-bottom: 1px solid #262626;
            margin-bottom: 20px;
        }}
        .nf-logo {{
            color: #E50914;
            font-size: 2.1rem;
            font-weight: 900;
            letter-spacing: 2px;
            font-family: 'Arial Black', sans-serif;
            margin: 0;
        }}
        .nf-tagline {{
            color: #b3b3b3;
            font-size: 0.92rem;
            margin: 0;
        }}
        .nf-hero {{
            direction: {t['dir']};
            text-align: {t['align']};
            background: linear-gradient(120deg, rgba(229,9,20,0.32) 0%, rgba(20,20,20,0.95) 60%, #181818 100%);
            border: 1px solid rgba(229,9,20,0.45);
            border-radius: 14px;
            padding: 28px 32px;
            margin-bottom: 22px;
        }}
        .nf-badge {{
            display: inline-block;
            background-color: #E50914;
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 4px;
            margin-bottom: 10px;
        }}
        .nf-hero-title {{
            font-size: 1.9rem;
            font-weight: 800;
            margin: 4px 0 10px 0;
            color: #ffffff;
        }}
        .nf-hero-meta {{
            color: #d4d4d4;
            font-size: 0.98rem;
            margin-bottom: 8px;
        }}
        .nf-card {{
            direction: {t['dir']};
            text-align: {t['align']};
            background: linear-gradient(180deg, #222222 0%, #181818 100%);
            border: 1px solid #2e2e2e;
            border-radius: 10px;
            padding: 18px;
            min-height: 195px;
            transition: transform 0.2s ease, border-color 0.2s ease;
            margin-bottom: 14px;
        }}
        .nf-card:hover {{
            transform: translateY(-4px);
            border-color: #E50914;
        }}
        .nf-card-match {{
            color: #46d369;
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 6px;
        }}
        .nf-card-title {{
            color: #ffffff;
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 8px;
            line-height: 1.4;
        }}
        .nf-pill {{
            display: inline-block;
            background: rgba(255,255,255,0.09);
            color: #e5e5e5;
            font-size: 0.76rem;
            padding: 2px 8px;
            border-radius: 4px;
            margin: 2px 3px 6px 0;
        }}
        .nf-card-reason {{
            color: #a3a3a3;
            font-size: 0.85rem;
            line-height: 1.5;
            margin-top: 8px;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 12px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: #1f1f1f;
            color: #e5e5e5;
            border-radius: 6px;
            padding: 8px 18px;
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: #E50914 !important;
            color: #ffffff !important;
        }}
        div.stButton > button {{
            background-color: #E50914;
            color: #ffffff;
            border: none;
            font-weight: 700;
            border-radius: 6px;
        }}
        div.stButton > button:hover {{
            background-color: #f40612;
            color: #ffffff;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_score(score, is_genre=False):
    if is_genre:
        return f"⭐ {score} / 5 ({t['rating_label']})"
    return f"{t['match_label']}: {score}"


def render_netflix_grid(items, is_genre=False):
    if not items:
        return
    cols = st.columns(min(len(items), 3))
    for idx, item in enumerate(items):
        genres_list = [g.strip() for g in str(item.get("genres", "")).split("|") if g.strip()][:3]
        pills_html = "".join([f'<span class="nf-pill"><bdi>{g}</bdi></span>' for g in genres_list])
        score_text = _format_score(item.get("score", 0), is_genre=is_genre)
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="nf-card">
                    <div class="nf-card-match">{score_text}</div>
                    <div class="nf-card-title"><bdi>{item['title']}</bdi></div>
                    <div>{pills_html}</div>
                    <div class="nf-card-reason">{t['reason_prefix']}: <bdi>{item['reason']}</bdi></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --- Top Brand Bar ---
st.markdown(
    f"""
    <div class="nf-header">
        <div class="nf-logo">{t['brand']}</div>
        <div class="nf-tagline">{t['tagline']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Metrics Row ---
try:
    metrics_data = requests.get(f"{API}/metrics?k=5", timeout=15).json()
    active_metrics = metrics_data.get("models", {}).get(mode_choice, metrics_data)
    c1, c2 = st.columns(2)
    c1.metric("Precision@5", active_metrics.get("Precision@5", 0.0))
    c2.metric("Recall@5", active_metrics.get("Recall@5", 0.0))

    models_dict = metrics_data.get("models", {})
    if models_dict:
        with st.expander(t["compare_title"]):
            rows = [
                {
                    t["model_col"]: k,
                    "Precision@5": v.get("Precision@5", 0.0),
                    "Recall@5": v.get("Recall@5", 0.0),
                }
                for k, v in models_dict.items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
except Exception:
    st.warning(t["api_warning"])

# --- Main Content ---
try:
    movies = requests.get(f"{API}/movies", timeout=15).json()
    movie_map = {f"{m['title']} ({m['genres']})": m["movieId"] for m in movies}

    with st.expander(t["rate_expander"]):
        selected_label = st.selectbox(t["choose_movie"], list(movie_map.keys()), key="rate_movie")
        rating_val = st.slider(t["rating_slider"], min_value=1.0, max_value=5.0, value=4.5, step=0.5)
        if st.button(t["save_rating"]):
            requests.post(
                f"{API}/ratings",
                json={
                    "user_id": int(user_id),
                    "movie_id": int(movie_map[selected_label]),
                    "rating": float(rating_val),
                },
                timeout=15,
            )
            st.success(t["saved_msg"])
            st.rerun()

    tab1, tab2, tab3 = st.tabs([t["tab_personal"], t["tab_similar"], t["tab_genre"]])

    with tab1:
        recs = (
            requests.get(
                f"{API}/recommendations/{int(user_id)}?top_k=6&mode={mode_choice}",
                timeout=15,
            )
            .json()
            .get("items", [])
        )
        if recs:
            top_pick = recs[0]
            st.markdown(
                f"""
                <div class="nf-hero">
                    <div class="nf-badge">{t['hero_badge']}</div>
                    <div class="nf-hero-title"><bdi>{top_pick['title']}</bdi></div>
                    <div class="nf-hero-meta"><bdi>{top_pick['genres'].replace('|', ' • ')}</bdi></div>
                    <div class="nf-card-match">{t['match_label']}: {top_pick['score']}</div>
                    <div class="nf-card-reason">{t['reason_prefix']}: <bdi>{top_pick['reason']}</bdi></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_netflix_grid(recs[1:], is_genre=False)

    with tab2:
        sim_label = st.selectbox(t["pick_similar"], list(movie_map.keys()), key="sim_movie")
        sim_id = movie_map[sim_label]
        sim_items = (
            requests.get(f"{API}/similar/{sim_id}?top_k=6", timeout=15)
            .json()
            .get("items", [])
        )
        render_netflix_grid(sim_items, is_genre=False)

    with tab3:
        all_genres = sorted(
            {
                g.strip()
                for m in movies
                for g in str(m.get("genres", "")).split("|")
                if g.strip() and g.strip() != "(no genres listed)"
            }
        )
        chosen_genre = st.selectbox(t["pick_genre"], all_genres, key="genre_select")
        genre_items = (
            requests.get(f"{API}/by-genre/{chosen_genre}?top_k=6", timeout=15)
            .json()
            .get("items", [])
        )
        render_netflix_grid(genre_items, is_genre=True)

except Exception:
    st.info(t["api_info"])
