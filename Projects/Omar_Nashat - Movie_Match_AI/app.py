import os
import json
from pathlib import Path

streamlit_dir = Path.home() / ".streamlit"
streamlit_dir.mkdir(parents=True, exist_ok=True)
cred_file = streamlit_dir / "credentials.toml"
if not cred_file.exists():
    cred_file.write_text('[general]\nemail = ""\n', encoding="utf-8")

import streamlit as st
import pickle
import requests
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import extra_streamlit_components as stx

st.set_page_config(
    page_title="Movie Match AI | منصتك السينمائية الذكية",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

cookie_manager = stx.CookieManager(key="mm_cookie_mgr")
all_cookies = cookie_manager.get_all()

def sync_watchlist_cookie(wl):
    cookie_manager.set("mm_watchlist", json.dumps(wl, ensure_ascii=False), max_age=365*24*60*60)

if all_cookies is not None:
    if not st.session_state.get("wl_initialized", False):
        saved_raw = all_cookies.get("mm_watchlist")
        if saved_raw:
            try:
                st.session_state.watchlist = json.loads(saved_raw) if isinstance(saved_raw, str) else saved_raw
            except:
                st.session_state.watchlist = []
        elif "watchlist" not in st.session_state:
            st.session_state.watchlist = []
        st.session_state.wl_initialized = True
else:
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = []

if 'selected_movie' not in st.session_state:
    st.session_state.selected_movie = "Avatar"

@st.cache_data(show_spinner=False)
def fetch_full_movie_data(movie_id):
    api_key = "8265bd1679663a7ea12ac168da84d2e8"
    url_en = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US&append_to_response=videos,credits"
    url_ar = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=ar"
    
    try:
        data_en = requests.get(url_en, timeout=6).json()
        data_ar = requests.get(url_ar, timeout=6).json()

        poster_path = data_ar.get('poster_path') or data_en.get('poster_path')
        backdrop_path = data_en.get('backdrop_path') or data_ar.get('backdrop_path')
        poster = f"https://image.tmdb.org/t/p/w500/{poster_path}" if poster_path else "https://via.placeholder.com/500x750/1e2235/ffffff?text=No+Poster"
        backdrop = f"https://image.tmdb.org/t/p/original/{backdrop_path}" if backdrop_path else ""

        rating = round(data_en.get('vote_average', 0), 1)
        year = (data_en.get('release_date') or data_ar.get('release_date') or 'N/A')[:4]
        runtime = data_en.get('runtime') or data_ar.get('runtime') or 0
        tagline = data_ar.get('tagline') or data_en.get('tagline') or ''
        genres = [g['name'] for g in data_en.get('genres', [])]

        overview_en = data_en.get('overview') or "No English overview available."
        overview_ar = data_ar.get('overview')
        if not overview_ar or overview_ar.strip() == "":
            if overview_en != "No English overview available.":
                try:
                    overview_ar = GoogleTranslator(source='en', target='ar').translate(overview_en)
                except:
                    overview_ar = "لا يتوفر ملخص باللغة العربية حالياً."
            else:
                overview_ar = "لا يتوفر ملخص باللغة العربية حالياً."

        trailer_key = None
        for vid in (data_ar.get('videos', {}).get('results', []) + data_en.get('videos', {}).get('results', [])):
            if vid.get('site') == 'YouTube' and vid.get('type') == 'Trailer':
                trailer_key = vid.get('key')
                break

        cast_list = []
        raw_cast = data_ar.get('credits', {}).get('cast', []) or data_en.get('credits', {}).get('cast', [])
        for actor in raw_cast[:4]:
            prof = actor.get('profile_path')
            img = f"https://image.tmdb.org/t/p/w185/{prof}" if prof else "https://via.placeholder.com/150/1e2235/ffffff?text=Actor"
            cast_list.append({"name": actor.get('name'), "character": actor.get('character'), "img": img})

        director = "Unknown"
        raw_crew = data_ar.get('credits', {}).get('crew', []) or data_en.get('credits', {}).get('crew', [])
        for crew in raw_crew:
            if crew.get('job') == 'Director':
                director = crew.get('name')
                break

        return {
            "poster": poster,
            "backdrop": backdrop,
            "rating": rating,
            "year": year,
            "runtime": runtime,
            "tagline": tagline,
            "genres": genres,
            "overview_en": overview_en,
            "overview_ar": overview_ar,
            "trailer_key": trailer_key,
            "cast": cast_list,
            "director": director
        }
    except:
        return {
            "poster": "https://via.placeholder.com/500x750/1e2235/ffffff?text=Offline",
            "backdrop": "",
            "rating": "N/A",
            "year": "",
            "runtime": 0,
            "tagline": "",
            "genres": [],
            "overview_en": "Unable to load details.",
            "overview_ar": "تعذر تحميل التفاصيل.",
            "trailer_key": None,
            "cast": [],
            "director": "Unknown"
        }

@st.cache_resource
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    movies_df = pickle.load(open(os.path.join(base_dir, 'movies.pkl'), 'rb')).reset_index(drop=True)
    if 'lang' not in movies_df.columns:
        movies_df['lang'] = 'en'
    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(movies_df['tags'].fillna(''))
    return movies_df, tfidf_matrix

movies, tfidf_matrix = load_data()

if st.session_state.selected_movie not in movies['title'].values:
    st.session_state.selected_movie = movies.iloc[0]['title']

current_movie_row = movies[movies['title'] == st.session_state.selected_movie].iloc[0]
hero_data = fetch_full_movie_data(current_movie_row.movie_id)

backdrop_css = f"""
    background: linear-gradient(to bottom, rgba(9, 11, 20, 0.35) 0%, rgba(9, 11, 20, 0.68) 45%, rgba(9, 11, 20, 0.95) 100%),
                url('{hero_data["backdrop"]}');
    background-size: cover;
    background-position: center 20%;
    background-attachment: fixed;
""" if hero_data["backdrop"] else "background: radial-gradient(circle at top right, #1a1c2e 0%, #090b14 70%);"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;900&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    :root {{
        color-scheme: dark;
    }}

    html, body, [class*="css"] {{
        font-family: 'Cairo', 'Plus Jakarta Sans', sans-serif;
    }}

    .stApp {{
        {backdrop_css}
        color: #f8fafc !important;
    }}

    #MainMenu, footer, header {{visibility: hidden;}}
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {{display: none;}}

    .navbar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        padding: 12px 28px;
        background: rgba(12, 15, 28, 0.72);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 18px;
        margin-bottom: 20px;
    }}

    .brand-logo {{
        font-size: 1.7rem;
        font-weight: 900;
        background: linear-gradient(90deg, #ff3b5c 0%, #ff8c42 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }}

    .nav-pill {{
        background: rgba(255, 255, 255, 0.09);
        padding: 6px 14px;
        border-radius: 50px;
        font-size: 0.85rem;
        color: #f1f5f9 !important;
        border: 1px solid rgba(255, 255, 255, 0.14);
    }}

    .hero-stage {{
        background: rgba(13, 17, 32, 0.65);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 24px;
        padding: 28px;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7);
        margin-bottom: 30px;
    }}

    .movie-main-title {{
        font-size: 2.35rem;
        font-weight: 900;
        color: #ffffff !important;
        text-shadow: 0 2px 12px rgba(0, 0, 0, 0.6);
        line-height: 1.25;
        margin-bottom: 6px;
    }}

    .tagline-text {{
        color: #cbd5e1 !important;
        font-style: italic;
        font-size: 1rem;
        margin-bottom: 14px;
    }}

    .meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
        margin-bottom: 16px;
        font-size: 0.92rem;
    }}

    .meta-chip {{
        background: rgba(9, 11, 20, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 5px 12px;
        border-radius: 10px;
        color: #f8fafc !important;
        font-weight: 600;
    }}

    .genre-pill {{
        background: linear-gradient(135deg, rgba(255, 59, 92, 0.25), rgba(255, 140, 66, 0.25));
        border: 1px solid rgba(255, 59, 92, 0.5);
        color: #ff8fa3 !important;
        padding: 4px 14px;
        border-radius: 50px;
        font-size: 0.85rem;
        font-weight: 700;
        display: inline-block;
        margin-right: 6px;
        margin-bottom: 6px;
    }}

    .story-ar {{
        background: rgba(9, 11, 20, 0.72);
        border-right: 4px solid #ff3b5c;
        border-radius: 14px;
        padding: 14px 18px;
        margin-top: 12px;
        direction: rtl;
        text-align: right;
        line-height: 1.75;
        font-size: 1rem;
        color: #f8fafc !important;
    }}

    .story-en {{
        background: rgba(9, 11, 20, 0.6);
        border-left: 4px solid #38bdf8;
        border-radius: 14px;
        padding: 12px 18px;
        margin-top: 10px;
        direction: ltr;
        text-align: left;
        line-height: 1.6;
        font-size: 0.92rem;
        color: #e2e8f0 !important;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}

    .cast-grid {{
        display: flex;
        gap: 12px;
        margin-top: 16px;
        flex-wrap: wrap;
    }}
    .cast-item {{
        display: flex;
        align-items: center;
        gap: 10px;
        background: rgba(9, 11, 20, 0.7);
        padding: 6px 14px 6px 6px;
        border-radius: 50px;
        border: 1px solid rgba(255, 255, 255, 0.14);
    }}
    .cast-item img {{
        width: 38px;
        height: 38px;
        border-radius: 50%;
        object-fit: cover;
    }}

    .rec-card {{
        background: rgba(15, 19, 34, 0.85);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 18px;
        padding: 12px;
        transition: all 0.35s cubic-bezier(0.22, 1, 0.36, 1);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.45);
        margin-bottom: 10px;
    }}
    .rec-card:hover {{
        transform: translateY(-10px);
        border-color: #ff3b5c;
        box-shadow: 0 20px 35px rgba(255, 59, 92, 0.32);
    }}
    .rec-poster {{
        width: 100%;
        aspect-ratio: 2/3;
        border-radius: 12px;
        object-fit: cover;
        margin-bottom: 10px;
    }}
    .rec-title {{
        font-size: 1rem;
        font-weight: 800;
        color: #ffffff !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 6px;
    }}
    .match-pill {{
        background: linear-gradient(90deg, #10b981, #059669);
        color: #fff !important;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 800;
    }}

    div.stButton > button {{
        background-color: rgba(15, 23, 42, 0.92) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 12px;
        font-weight: 700;
        transition: all 0.25s ease;
    }}
    div.stButton > button p {{
        color: #f8fafc !important;
    }}
    div.stButton > button:hover {{
        background-color: #ff3b5c !important;
        border-color: #ff3b5c !important;
        color: #ffffff !important;
    }}
    div.stButton > button:hover p {{
        color: #ffffff !important;
    }}
    div[data-baseweb="select"] > div {{
        background-color: rgba(15, 23, 42, 0.95) !important;
        color: #f8fafc !important;
        border-color: rgba(255, 255, 255, 0.22) !important;
    }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] input {{
        color: #f8fafc !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 12px;
    }}
    div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p {{
        color: #f8fafc !important;
    }}
</style>
""", unsafe_allow_html=True)

def recommend(movie, num_recommendations=5):
    movie_index = movies[movies['title'] == movie].index[0]
    target_lang = movies.iloc[movie_index]['lang']
    
    sim_scores = linear_kernel(tfidf_matrix[movie_index], tfidf_matrix).flatten()
    lang_bonus = (movies['lang'] == target_lang).astype(float) * 0.08
    adjusted_scores = sim_scores + lang_bonus
    
    top_indices = adjusted_scores.argsort()[::-1]
    top_indices = [idx for idx in top_indices if idx != movie_index][:num_recommendations]

    recommendations = []
    for idx in top_indices:
        movie_id = movies.iloc[idx].movie_id
        title = movies.iloc[idx].title
        raw_score = sim_scores[idx]
        match_percentage = min(99, max(68, int(raw_score * 100) + 48))
        details = fetch_full_movie_data(movie_id)
        recommendations.append({
            "title": title,
            "match": match_percentage,
            "details": details
        })
    return recommendations

st.markdown(f"""
<div class="navbar">
    <div class="brand-logo">🎬 Movie Match AI</div>
    <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap;">
        <span class="nav-pill">📌 قائمة المشاهدة: {len(st.session_state.watchlist)}</span>
    </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.watchlist:
    filter_col, search_col1, wl_col, search_col2 = st.columns([1.2, 2.3, 1.3, 0.9], gap="small")
else:
    filter_col, search_col1, search_col2 = st.columns([1.2, 2.8, 1], gap="small")

with filter_col:
    lang_choice = st.selectbox(
        "التصنيف",
        ["🌍 الكل (مصري + أجنبي)", "🇪🇬 مصري فقط", "🎬 أجنبي فقط"],
        index=0,
        label_visibility="collapsed"
    )

if lang_choice == "🇪🇬 مصري فقط":
    filtered_movies = movies[movies['lang'] == 'eg']
elif lang_choice == "🎬 أجنبي فقط":
    filtered_movies = movies[movies['lang'] == 'en']
else:
    filtered_movies = movies

movie_titles = list(filtered_movies['title'].values)

with search_col1:
    if st.session_state.selected_movie in movie_titles:
        default_idx = movie_titles.index(st.session_state.selected_movie)
    else:
        default_idx = 0
        if movie_titles:
            st.session_state.selected_movie = movie_titles[0]

    selected_from_box = st.selectbox(
        "🔍 ابحث عن أي فيلم:",
        movie_titles,
        index=default_idx,
        label_visibility="collapsed"
    )
    if selected_from_box != st.session_state.selected_movie:
        st.session_state.selected_movie = selected_from_box
        st.rerun()

if st.session_state.watchlist:
    with wl_col:
        wl_options = ["📌 قائمة المشاهدة..."] + st.session_state.watchlist
        chosen_wl = st.selectbox(
            "قائمة المشاهدة",
            wl_options,
            index=0,
            label_visibility="collapsed"
        )
        if chosen_wl != "📌 قائمة المشاهدة..." and chosen_wl != st.session_state.selected_movie:
            st.session_state.selected_movie = chosen_wl
            st.rerun()

with search_col2:
    if st.button("🎲 عشوائي", use_container_width=True):
        st.session_state.selected_movie = filtered_movies.sample(1).iloc[0].title
        st.rerun()

if lang_choice == "🇪🇬 مصري فقط":
    eg_samples = filtered_movies['title'].head(6).tolist()
    quick_movies = eg_samples
else:
    eg_top = movies[movies['lang'] == 'eg']['title'].head(3).tolist()
    en_top = ["Inception", "Interstellar", "The Dark Knight"]
    quick_movies = eg_top + [m for m in en_top if m in movie_titles]

q_cols = st.columns(len(quick_movies))
for idx, q_title in enumerate(quick_movies):
    short_label = q_title.split("(")[0].strip()[:18]
    with q_cols[idx]:
        if st.button(f"🔥 {short_label}", key=f"q_{idx}_{q_title}", use_container_width=True):
            st.session_state.selected_movie = q_title
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

st.markdown('<div class="hero-stage">', unsafe_allow_html=True)
h_col1, h_col2 = st.columns([1, 2.8], gap="large")

with h_col1:
    st.image(hero_data["poster"], use_container_width=True)
    
    in_watchlist = st.session_state.selected_movie in st.session_state.watchlist
    btn_label = "✅ في قائمة المشاهدة (إزالة)" if in_watchlist else "➕ أضف لقائمة المشاهدة"
    if st.button(btn_label, use_container_width=True):
        if in_watchlist:
            st.session_state.watchlist.remove(st.session_state.selected_movie)
        else:
            st.session_state.watchlist.append(st.session_state.selected_movie)
        sync_watchlist_cookie(st.session_state.watchlist)
        st.rerun()

with h_col2:
    lang_badge = "🇪🇬 فيلم مصري" if current_movie_row.lang == 'eg' else "🎬 فيلم أجنبي"
    st.markdown(f'<div class="movie-main-title">{st.session_state.selected_movie}</div>', unsafe_allow_html=True)
    if hero_data["tagline"]:
        st.markdown(f'<div class="tagline-text">"{hero_data["tagline"]}"</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="meta-row">
        <span class="meta-chip">{lang_badge}</span>
        <span class="meta-chip" style="color: #fbbf24 !important;">⭐ {hero_data['rating']} / 10</span>
        <span class="meta-chip">📅 {hero_data['year']}</span>
        <span class="meta-chip">⏱️ {hero_data['runtime']} دقيقة</span>
        <span class="meta-chip">🎥 إخراج: {hero_data['director']}</span>
    </div>
    """, unsafe_allow_html=True)

    genres_html = "".join([f'<span class="genre-pill">{g}</span>' for g in hero_data["genres"]])
    st.markdown(genres_html, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="story-ar">
        <strong style="color: #ff758f !important;">📖 القصة (بالعربية):</strong><br>
        {hero_data["overview_ar"]}
    </div>
    <div class="story-en">
        <strong style="color: #38bdf8 !important;">🌐 Overview (English):</strong><br>
        {hero_data["overview_en"]}
    </div>
    """, unsafe_allow_html=True)

    if hero_data["cast"]:
        cast_cards = "".join([
            f'<div class="cast-item"><img src="{actor["img"]}" alt="{actor["name"]}"><div><div style="font-size:0.85rem;font-weight:700;color:#fff;">{actor["name"]}</div><div style="font-size:0.72rem;color:#cbd5e1;">{actor["character"]}</div></div></div>'
            for actor in hero_data["cast"]
        ])
        st.markdown(f'<div class="cast-grid">{cast_cards}</div>', unsafe_allow_html=True)

    if hero_data["trailer_key"]:
        with st.expander("▶️ مشاهدة الإعلان الرسمي للفيلم (Watch Official Trailer)"):
            st.video(f"https://www.youtube.com/watch?v={hero_data['trailer_key']}")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown(f"### ✨ ترشيحات الذكاء الاصطناعي المشابهة لـ **{st.session_state.selected_movie}**")
recs = recommend(st.session_state.selected_movie, 5)

rec_cols = st.columns(5, gap="medium")
for idx, col in enumerate(rec_cols):
    item = recs[idx]
    det = item["details"]
    with col:
        st.markdown(
            f'<div class="rec-card">'
            f'<img class="rec-poster" src="{det["poster"]}" alt="{item["title"]}">'
            f'<div class="rec-title" title="{item["title"]}">{item["title"]}</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span class="match-pill">{item["match"]}% تطابق</span>'
            f'<span style="color:#fbbf24;font-weight:700;font-size:0.85rem;">⭐ {det["rating"]}</span>'
            f'</div>'
            f'<div style="color:#cbd5e1;font-size:0.78rem;margin-top:8px;">📅 {det["year"]} • {", ".join(det["genres"][:2])}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
        if st.button("استكشف الفيلم 🔍", key=f"rec_{idx}_{item['title']}", use_container_width=True):
            st.session_state.selected_movie = item['title']
            st.rerun()

if st.session_state.watchlist:
    st.markdown("---")
    wl_header_col1, wl_header_col2 = st.columns([4, 1])
    with wl_header_col1:
        st.markdown(f"### 📌 قائمة المشاهدة الخاصة بك ({len(st.session_state.watchlist)} أفلام)")
    with wl_header_col2:
        if st.button("🗑️ مسح القائمة بالكامل", use_container_width=True):
            st.session_state.watchlist = []
            sync_watchlist_cookie(st.session_state.watchlist)
            st.rerun()

    for row_start in range(0, len(st.session_state.watchlist), 5):
        row_items = st.session_state.watchlist[row_start:row_start+5]
        w_cols = st.columns(5, gap="medium")
        for i, w_title in enumerate(row_items):
            if w_title in movies['title'].values:
                w_row = movies[movies['title'] == w_title].iloc[0]
                w_det = fetch_full_movie_data(w_row.movie_id)
                with w_cols[i]:
                    st.markdown(
                        f'<div class="rec-card">'
                        f'<img class="rec-poster" src="{w_det["poster"]}" alt="{w_title}">'
                        f'<div class="rec-title" title="{w_title}">{w_title}</div>'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                        f'<span style="color:#cbd5e1;font-size:0.8rem;">📅 {w_det["year"]}</span>'
                        f'<span style="color:#fbbf24;font-weight:700;font-size:0.85rem;">⭐ {w_det["rating"]}</span>'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    btn_c1, btn_c2 = st.columns([2.2, 1])
                    with btn_c1:
                        if st.button("عرض 🎬", key=f"wl_view_{w_title}", use_container_width=True):
                            st.session_state.selected_movie = w_title
                            st.rerun()
                    with btn_c2:
                        if st.button("❌", key=f"wl_del_{w_title}", use_container_width=True):
                            st.session_state.watchlist.remove(w_title)
                            sync_watchlist_cookie(st.session_state.watchlist)
                            st.rerun()

st.markdown("""
<div dir="ltr" style="
    margin-top: 50px;
    padding: 18px;
    background: rgba(12, 15, 28, 0.65);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    text-align: center;
    color: #cbd5e1;
    font-size: 0.92rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
">
    Designed & Developed by 
    <a href="https://github.com/Omarnashatt" target="_blank" style="
        text-decoration: none;
        font-weight: 800;
        background: linear-gradient(90deg, #ff3b5c 0%, #ff8c42 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    ">Eng. Omar Nashat</a> 💻
</div>
""", unsafe_allow_html=True)

if __name__ == '__main__':
    import sys
    from streamlit.web import cli as stcli
    if not st.runtime.exists():
        sys.argv = ["streamlit", "run", __file__, "--browser.gatherUsageStats", "false"]
        sys.exit(stcli.main())
