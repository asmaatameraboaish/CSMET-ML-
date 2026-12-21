"""CineMatch product UI: loads persisted artifacts and never trains models."""
from __future__ import annotations
import html, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.catalog import map_local_history_to_expanded
from src.config import ARTIFACTS, DATA_PROCESSED, DATABASE, RESULTS, ensure_directories
from src.database import add_watchlist, create_user, initialize, list_users, remove_watchlist, user_ratings, upsert_rating, watchlist_movies
from src.recommendations import STRATEGIES, RecommendationResponse, recommend_for_profile

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 5% 0,#29345f,#101321 38%,#090b12 78%);color:#f4f6fb}.hero{padding:2rem 2.3rem;border:1px solid #39436b;border-radius:22px;background:linear-gradient(120deg,#5d49bd,#172448);margin-bottom:1.2rem}.hero h1{font-size:2.7rem;margin:0;color:#fff}.hero p{color:#dce0f5;font-size:1.05rem}.eyebrow{font-size:.75rem;letter-spacing:.12rem;text-transform:uppercase;color:#b9c4ff;font-weight:700}.movie-card{background:linear-gradient(145deg,#1d2338,#111520);border:1px solid #343b58;border-radius:16px;padding:1rem;min-height:170px;margin-bottom:.8rem}.poster{height:48px;width:48px;float:right;border-radius:12px;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#ff8a4c,#c64179);font-size:1.4rem;font-weight:700}.movie-title{font-weight:700;font-size:1rem;padding-right:54px}.meta,.note{color:#b3bdd7;font-size:.82rem}.tag{display:inline-block;padding:.13rem .43rem;margin:.1rem .13rem .1rem 0;border-radius:99px;font-size:.72rem;background:#313c63;color:#e1e6ff}.status{padding:.8rem 1rem;border-radius:12px;background:#16223c;border:1px solid #345180;margin:.75rem 0}.stButton>button{border-radius:9px;background:#4d5cb3;color:#fff;border:1px solid #7787dd}</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_resources():
    files=[ARTIFACTS/"svd_model.joblib",ARTIFACTS/"content_model.joblib",ARTIFACTS/"popularity_model.joblib",ARTIFACTS/"model_metadata.json",DATA_PROCESSED/"ratings_clean.csv",DATA_PROCESSED/"movies_clean.csv"]
    missing=[str(x.relative_to(Path.cwd())) for x in files if not x.exists()]
    if missing:return None,missing
    movies=pd.read_csv(DATA_PROCESSED/"movies_clean.csv")
    out={"svd":joblib.load(files[0]),"content":joblib.load(files[1]),"popularity":joblib.load(files[2]),"metadata":json.loads(files[3].read_text()),"ratings":pd.read_csv(files[4]),"movies":movies}
    expanded,model=DATA_PROCESSED/"expanded_catalog.csv",ARTIFACTS/"expanded_content_model.joblib"
    if expanded.exists() and model.exists():
        out["expanded_movies"]=pd.read_csv(expanded);out["expanded_content"]=joblib.load(model);out["expanded_metadata"]=json.loads((ARTIFACTS/"expanded_catalog_metadata.json").read_text())
    return out,[]

def local_history(uid):
    frame=user_ratings(DATABASE,uid)
    return frame.assign(user_id=-uid,timestamp=0) if not frame.empty else pd.DataFrame(columns=["movie_id","rating","user_id","timestamp"])
def year(title):
    text=str(title);return text[-5:-1] if len(text)>5 and text.endswith(")") and text[-5:-1].isdigit() else "Year unavailable"
def card(row,label=None,score=None,reason=None):
    tags="".join(f'<span class="tag">{html.escape(x)}</span>' for x in str(row.get("genres","")).split("|") if x)
    released=row.get("release_year",year(row.get("title","")));title=html.escape(str(row.get("title","Untitled")))
    tail=(f'<p class="note"><b>{html.escape(label)}:</b> {score:.1%}</p>' if label and score is not None and pd.notna(score) else "")+(f'<p class="note">{html.escape(reason)}</p>' if reason else "")
    st.markdown(f'<div class="movie-card"><div class="poster">{title[:1].upper() or "?"}</div><div class="movie-title">{title}</div><div class="meta">{released}</div>{tags}{tail}</div>',unsafe_allow_html=True)
def table_for(resources, ranked):return ranked.merge(resources["movies"],on="movie_id",how="left")
def select_profile(resources):
    kind=st.sidebar.radio("Profile",["MovieLens demo user","Local user"],key="profile_kind")
    if kind.startswith("MovieLens"):
        uid=int(st.sidebar.selectbox("Demo user",sorted(resources["ratings"].user_id.unique())));return "demo",uid,resources["ratings"][resources["ratings"].user_id==uid]
    users=list_users(DATABASE)
    if users.empty:return None
    ids=users.id.astype(int).tolist();uid=int(st.sidebar.selectbox("Local profile",ids,format_func=lambda x:users.loc[users.id==x,"display_name"].iloc[0]));return "local",uid,local_history(uid)
def reason(resources,history,row,response):
    liked=history[history.rating>=4].merge(resources["movies"][["movie_id","genres"]],on="movie_id",how="left")
    common=sorted({g for x in liked.genres.dropna() for g in str(x).split("|")} & set(str(row.genres).split("|")))
    text="Shares liked genres: "+", ".join(common)+"." if common else "Ranks from your saved profile."
    if pd.notna(row.get("cf_score",np.nan)):text+=f" Collaborative {row.cf_score:.2f}; content {row.content_score:.2f}."
    return text

ensure_directories();initialize(DATABASE);resources,missing=load_resources()
if resources is None:st.error("Saved models are missing: "+", ".join(missing));st.stop()
with st.sidebar:
    st.markdown("## 🎬 CineMatch");st.caption("Discover Your Next Favorite Movie")
    page=st.radio("Navigate",["Home","Discover","Recommendations","Similar movies","Profile & watchlist","Model insights"])
    st.caption("1M SVD benchmark + optional modern discovery catalog")

if page=="Home":
    st.markdown('<div class="hero"><div class="eyebrow">CineMatch</div><h1>Discover Your Next Favorite Movie</h1><p>Choose a real recommendation algorithm and see why each title appears.</p></div>',unsafe_allow_html=True)
    eda=resources["metadata"]["eda"];cols=st.columns(4)
    for col,(name,value) in zip(cols,[("Ratings",f"{eda['ratings']:,}"),("Users",f"{eda['users']:,}"),("1M movies",f"{eda['catalog_movies']:,}"),("Sparsity",f"{eda['sparsity']:.2%}")]):col.metric(name,value)
    query=st.text_input("Find a movie",placeholder="Try Parasite, Oppenheimer, or Toy Story")
    if query:
        catalog=resources.get("expanded_movies",resources["movies"]);matches=catalog[catalog.title.str.contains(query,case=False,na=False)].head(9);cols=st.columns(3)
        for n,(_,row) in enumerate(matches.iterrows()):
            with cols[n%3]:card(row)
    if "expanded_metadata" in resources:st.success(f"Modern discovery enabled: {resources['expanded_metadata']['movies_after_2010']:,} movies after 2010.")
    st.write("SVD learns from ratings, content filtering compares TF-IDF genre vectors, and hybrid blends normalized signals when collaborative evidence is available.")

elif page=="Discover":
    st.markdown('<div class="hero"><div class="eyebrow">Browse</div><h1>Movie discovery</h1><p>Modern catalog browsing stays separate from the evaluated MovieLens 1M SVD benchmark.</p></div>',unsafe_allow_html=True)
    source=resources.get("expanded_movies",resources["movies"]).copy()
    if "release_year" not in source:source["release_year"]=source.title.map(lambda x:int(year(x)) if year(x).isdigit() else np.nan)
    search=st.text_input("Search title");genres=sorted({g for x in source.genres.dropna() for g in str(x).split("|")});wanted=st.multiselect("Genres",genres);years=source.release_year.dropna().astype(int)
    selected_years=st.slider("Release year",int(years.min()),int(years.max()),(int(years.min()),int(years.max())))
    if search:source=source[source.title.str.contains(search,case=False,na=False)]
    if wanted:source=source[source.genres.fillna("").apply(lambda x:all(g in str(x).split("|") for g in wanted))]
    source=source[source.release_year.between(*selected_years)];st.caption(f"{len(source):,} matching movies")
    rows=source.head(24);cols=st.columns(4)
    for n,(_,row) in enumerate(rows.iterrows()):
        with cols[n%4]:card(row)
    if not source.empty:
        ident="catalog_movie_id" if "catalog_movie_id" in source else "movie_id";selected=st.selectbox("Open movie details",source[ident].head(250),format_func=lambda x:source.loc[source[ident]==x,"title"].iloc[0]);detail=source.loc[source[ident]==selected].iloc[0]
        st.subheader("Movie details");card(detail)
        if "ml1m_movie_id" in detail.index and pd.isna(detail.ml1m_movie_id):st.info("No trained 1M SVD factor exists for this title. It remains available for content-based discovery and Similar Movies.")

elif page=="Recommendations":
    st.markdown('<div class="hero"><div class="eyebrow">Personalize</div><h1>Your recommendations</h1><p>Your algorithm choice remains visible. CineMatch explains trained SVD, local fold-in, content, and fallback behavior.</p></div>',unsafe_allow_html=True)
    profile=select_profile(resources)
    if profile is None:st.info("Create a local profile in Profile & Watchlist.")
    else:
        kind,uid,history=profile;strategy=st.selectbox("Recommendation strategy",list(STRATEGIES));st.info(STRATEGIES[strategy]);count=st.slider("Number of recommendations",5,30,12)
        response=recommend_for_profile(strategy,kind,uid,history,resources["movies"].movie_id.astype(int),resources["svd"],resources["content"],resources["popularity"],resources["metadata"]["selected_hybrid_alpha"],count)
        st.markdown(f'<div class="status"><b>Selected:</b> {html.escape(response.selected_strategy)}<br/><b>Active method:</b> {html.escape(response.effective_strategy)}<br/>{html.escape(response.detail)}<br/><b>Profile:</b> {"MovieLens demonstration user" if kind=="demo" else "local user"}</div>',unsafe_allow_html=True)
        shown=table_for(resources,response.frame);cols=st.columns(3)
        if shown.empty:st.info("No recommendations yet. Add liked movies, or choose the popularity baseline.")
        for n,(_,row) in enumerate(shown.iterrows()):
            with cols[n%3]:
                label="Predicted rating" if pd.notna(row.get("predicted_rating",np.nan)) else "Recommendation score";score=float(row.get("predicted_rating",row.score))/5 if label=="Predicted rating" else float(row.score);card(row,label,score,reason(resources,history,row,response))
        if kind=="local" and strategy=="Content-Based Filtering" and "expanded_movies" in resources:
            mapped=map_local_history_to_expanded(history,resources["expanded_movies"])
            if not mapped.empty:
                extra=resources["expanded_content"].recommend(mapped,count).merge(resources["expanded_movies"],left_on="movie_id",right_on="catalog_movie_id",how="left");st.subheader("Modern content-based discovery");st.caption("Genre similarity only. Expanded titles without a 1M mapping never receive a fabricated SVD prediction.");cols=st.columns(3)
                for n,(_,row) in enumerate(extra.iterrows()):
                    with cols[n%3]:card(row,"Genre similarity",float(row.score),"Matches your mapped local genre profile.")

elif page=="Similar movies":
    st.markdown('<div class="hero"><div class="eyebrow">Explore</div><h1>Similar movies</h1><p>Genre Similarity uses TF-IDF genre vectors and cosine similarity. It is not a rating or probability.</p></div>',unsafe_allow_html=True)
    expanded="expanded_movies" in resources and st.toggle("Search expanded modern catalog",True)
    catalog,content,ident=(resources["expanded_movies"],resources["expanded_content"],"catalog_movie_id") if expanded else (resources["movies"],resources["content"],"movie_id")
    lookup=st.text_input("Find a title for similarity",placeholder="Search before selecting a modern title")
    choices=catalog[catalog.title.str.contains(lookup,case=False,na=False)] if lookup else catalog.head(250)
    st.caption(f"Choose from {len(choices):,} displayed titles" + ("; refine the search to find more." if not lookup and len(catalog)>len(choices) else "."))
    selected=st.selectbox("Choose a movie",choices[ident],format_func=lambda x:choices.loc[choices[ident]==x,"title"].iloc[0]);movie=catalog.loc[catalog[ident]==selected].iloc[0];ranked=content.similar_movies(selected,12).merge(catalog,left_on="movie_id",right_on=ident,how="left");cols=st.columns(3)
    for n,(_,row) in enumerate(ranked.iterrows()):
        common=sorted(set(str(movie.genres).split("|"))&set(str(row.genres).split("|")));text="Identical genre feature vector." if float(row.score)==1 else ("Shared genres: "+", ".join(common)+"." if common else "Genre vectors overlap weakly.")
        with cols[n%3]:card(row,"Genre Similarity",float(row.score),text)

elif page=="Profile & watchlist":
    st.markdown('<div class="hero"><div class="eyebrow">Profile</div><h1>Your movie shelf</h1><p>Store ratings, activate SVD fold-in with five known movies, and manage a persistent watchlist.</p></div>',unsafe_allow_html=True)
    users=list_users(DATABASE)
    if users.empty:
        name=st.text_input("Profile name")
        if st.button("Create local profile",disabled=not name.strip()):
            try:st.session_state.local_user=create_user(DATABASE,name);st.success("Profile created.");st.rerun()
            except Exception as exc:st.error(f"Could not create profile: {exc}")
    else:
        ids=users.id.astype(int).tolist();uid=int(st.selectbox("Local profile",ids,format_func=lambda x:users.loc[users.id==x,"display_name"].iloc[0]));history=local_history(uid);stats=st.columns(3);stats[0].metric("Rated movies",len(history));stats[1].metric("Watchlist",len(watchlist_movies(DATABASE,uid)));stats[2].metric("Fold-in eligible",int(history.movie_id.isin(resources["movies"].movie_id).sum()))
        movie=st.selectbox("Rate a movie",resources["movies"].movie_id,format_func=lambda x:resources["movies"].loc[resources["movies"].movie_id==x,"title"].iloc[0]);rating=st.slider("Your rating",1.,5.,4.,.5)
        if st.button("Save rating"):upsert_rating(DATABASE,uid,int(movie),rating);st.success("Rating saved.");st.rerun()
        if not history.empty:st.subheader("Rating history");st.dataframe(table_for(resources,history)[["title","genres","rating"]],width="stretch",hide_index=True)
        watched=watchlist_movies(DATABASE,uid);watch=resources["movies"][resources["movies"].movie_id.isin(watched)];st.subheader("Watchlist")
        if watch.empty:st.info("Your watchlist is empty.")
        else:
            cols=st.columns(3)
            for n,(_,row) in enumerate(watch.iterrows()):
                with cols[n%3]:card(row)
        add=st.selectbox("Add movie to watchlist",resources["movies"].movie_id,format_func=lambda x:resources["movies"].loc[resources["movies"].movie_id==x,"title"].iloc[0])
        if st.button("Add to watchlist"):add_watchlist(DATABASE,uid,int(add));st.success("Added.");st.rerun()
        if not watch.empty:
            remove=st.selectbox("Remove movie",watch.movie_id,format_func=lambda x:watch.loc[watch.movie_id==x,"title"].iloc[0])
            if st.button("Remove from watchlist"):remove_watchlist(DATABASE,uid,int(remove));st.success("Removed.");st.rerun()

else:
    st.markdown('<div class="hero"><div class="eyebrow">Evaluate</div><h1>Model insights</h1><p>Verified 1M evaluation and transparent model behavior.</p></div>',unsafe_allow_html=True)
    results=json.loads(RESULTS.read_text()) if RESULTS.exists() else None
    if results:
        cols=st.columns(4)
        for col,(label,value) in zip(cols,[("Test users",results["collaborative_svd"]["evaluated_users"]),("SVD RMSE",f"{results['collaborative_svd']['rmse']:.4f}"),("SVD MAE",f"{results['collaborative_svd']['mae']:.4f}"),("Hybrid α",results["hybrid_alpha"])]):col.metric(label,value)
        rows=[]
        for key,label in (("popularity","Popularity"),("content","Content TF-IDF"),("collaborative_svd","Collaborative SVD"),("hybrid","Hybrid")):
            x=results[key];rows.append({"Model":label,"Precision@10":x["precision_at_10"],"Recall@10":x["recall_at_10"],"NDCG@10":x["ndcg_at_10"],"Catalog coverage":x["catalog_coverage"]})
        frame=pd.DataFrame(rows);st.subheader("Complete untouched chronological test");st.caption(results["evaluation_scope"]);st.bar_chart(frame.set_index("Model")[["NDCG@10","Catalog coverage"]]);st.dataframe(frame,width="stretch",hide_index=True);st.info("RMSE and MAE apply only to calibrated SVD rating prediction. Hybrid is a ranking blend.")
    st.subheader("Training configuration");st.dataframe(pd.DataFrame([resources["metadata"]["selected_svd_params"]]),width="stretch",hide_index=True);st.write(f"Validation selection: **{resources['metadata']['validation_mode']}**.")
    with st.expander("Technical metadata"):st.json(resources["metadata"])
