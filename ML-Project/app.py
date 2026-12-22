from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data_loader import DATA_DIR, load_dataset
from src.evaluation import load_metrics
from src.predict import load_model, predict_review

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CineSense | Sentiment Analysis", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
try:
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
except OSError:
    pass

@st.cache_data(show_spinner=False)
def get_metrics():
    return load_metrics()

@st.cache_data(show_spinner="Loading the IMDb dataset…")
def get_dataset():
    return load_dataset()

@st.cache_resource(show_spinner="Loading model…")
def get_model(name):
    return load_model(name)

def metric_chart(data):
    rows=[]
    titles={"naive_bayes":"Multinomial Naive Bayes", "logistic_regression":"Logistic Regression"}
    for model, scores in data["models"].items():
        for metric in ["accuracy", "precision", "recall", "f1"]: rows.append({"Model":titles[model], "Metric":metric.title(), "Score":scores[metric]})
    fig=px.bar(pd.DataFrame(rows), x="Metric", y="Score", color="Model", barmode="group", text_auto=".3f", color_discrete_sequence=["#3E8E7E", "#123B36"], title="Held-out model comparison")
    fig.update_yaxes(range=[0,1], tickformat=".0%", gridcolor="#A9CDB8")
    fig.update_layout(paper_bgcolor="#E4EEEA", plot_bgcolor="#E4EEEA", font_color="#123B36")
    fig.update_layout(height=390, margin=dict(t=60,b=30), legend_title_text="")
    return fig

PAGES = ["Home Dashboard", "Sentiment Prediction", "Model Performance", "Dataset Explorer", "NLP & Algorithms", "About Project"]
with st.sidebar:
    st.markdown("<div class='brand-mark'>🎬 <span>CineSense</span></div>", unsafe_allow_html=True)
    st.caption("IMDb Review Intelligence")
    page = st.radio("NAVIGATION", PAGES, label_visibility="visible")
    st.divider()
    st.markdown("**Sentiment Analysis**")
    st.caption("NLP · TF-IDF · Machine Learning")
    st.caption("University project edition")

st.markdown("<div class='eyebrow'>NLP · MACHINE LEARNING · IMDb</div>", unsafe_allow_html=True)
try:
    metrics = get_metrics()
except Exception as exc:
    metrics = None
    if page == "Home Dashboard":
        st.title("Sentiment Analysis Using Machine Learning")
        st.error(f"Project artifacts are not ready: {exc}")
        st.info("Place the dataset in data/ and train the models with `python -m src.train`.")
        st.stop()

if page == "Home Dashboard":
    st.title("Understand the feeling behind every review.")
    st.markdown("A machine learning workspace for classifying IMDb movie reviews as positive or negative, with transparent model evaluation.")
    if metrics:
        best = metrics["best_model"]
        model_label = "Naive Bayes" if best == "naive_bayes" else "Logistic Regression"
        cols = st.columns(4)
        cards = [("TOTAL REVIEWS", f"{metrics['total_reviews']:,}", "deduplicated records"), ("POSITIVE REVIEWS", f"{metrics['positive_reviews']:,}", "from the local dataset"), ("NEGATIVE REVIEWS", f"{metrics['negative_reviews']:,}", "from the local dataset"), ("BEST MODEL", model_label, f"F1 {metrics['models'][best]['f1']:.1%}")]
        for col, (label, value, note) in zip(cols, cards):
            with col: st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>", unsafe_allow_html=True)
        st.subheader("Your model workflow")
        steps = st.columns(5)
        for col, number, title, desc in zip(steps, ["01", "02", "03", "04", "05"], ["Inspect", "Normalize", "Vectorize", "Classify", "Evaluate"], ["Find the real review and label columns", "Clean HTML and retain negation", "TF-IDF with uni- and bigrams", "Compare two supervised models", "Measure both on one held-out split"]):
            with col: st.markdown(f"<div class='step-card'><small>{number}</small><h4>{title}</h4><p>{desc}</p></div>", unsafe_allow_html=True)
        st.subheader("Model snapshot")
        st.plotly_chart(metric_chart(metrics), use_container_width=True)
        st.caption(f"Training: {metrics['train_size']:,} · Testing: {metrics['test_size']:,} · Stratified 80/20 split")

elif page == "Sentiment Prediction":
    st.title("Sentiment prediction")
    st.write("Enter a movie review and choose a model to see its predicted sentiment and confidence.")
    options = {"Naive Bayes": "naive_bayes", "Logistic Regression": "logistic_regression", "Best Performing Model": metrics["best_model"] if metrics else "logistic_regression"}
    choice = st.selectbox("Prediction algorithm", list(options))
    review = st.text_area("Movie review", height=240, placeholder="Paste or write a movie review here…", max_chars=50000)
    predict_col, clear_col = st.columns([1, 5])
    with predict_col: submitted = st.button("Analyze review", type="primary", use_container_width=True)
    with clear_col:
        if st.button("Clear review"): st.session_state.review_text = ""; st.rerun()
    if submitted:
        if not review.strip(): st.warning("Please enter a review before analyzing it.")
        else:
            try:
                result = predict_review(review, get_model(options[choice]))
                positive = result["sentiment"] == "positive"
                color = "#3E8E7E" if positive else "#123B36"
                st.markdown(f"<div class='result-card' style='border-left:6px solid {color}'><div class='metric-label'>PREDICTED SENTIMENT</div><div class='metric-value' style='color:{color}'>{result['sentiment'].title()}</div><div class='metric-note'>{choice} · {result['confidence']:.1%} confidence</div></div>", unsafe_allow_html=True)
                st.progress(result["confidence"], text="Prediction confidence")
                st.plotly_chart(go.Figure(go.Bar(x=list(result["probabilities"].keys()), y=list(result["probabilities"].values()), marker_color=["#123B36" if x == "negative" else "#3E8E7E" for x in result["probabilities"]])).update_layout(title="Class probabilities", yaxis=dict(range=[0,1], tickformat=".0%", title="Probability"), xaxis_title="Sentiment", height=300, margin=dict(t=55,b=30), paper_bgcolor="#E4EEEA", plot_bgcolor="#E4EEEA", font_color="#123B36"), use_container_width=True)
            except Exception as exc: st.error(f"Could not analyze this review: {exc}")

elif page == "Model Performance":
    st.title("Model performance")
    st.write("Both classifiers use the same stratified holdout set. The best model is selected by F1-score.")
    if not metrics: st.warning("Train models first."); st.stop()
    model_label = {"naive_bayes": "Multinomial Naive Bayes", "logistic_regression": "Logistic Regression"}
    best = metrics["best_model"]
    st.success(f"Best F1-score: {model_label[best]} ({metrics['models'][best]['f1']:.3f})")
    st.plotly_chart(metric_chart(metrics), use_container_width=True)
    for key in ["naive_bayes", "logistic_regression"]:
        info = metrics["models"][key]
        with st.expander(f"{model_label[key]} · F1 {info['f1']:.3f}", expanded=True):
            cols = st.columns(4)
            for col, metric in zip(cols, ["accuracy", "precision", "recall", "f1"]): col.metric(metric.title(), f"{info[metric]:.3f}")
            left, right = st.columns([1, 1.2])
            with left:
                cm = info["confusion_matrix"]
                fig = px.imshow(cm, text_auto=True, x=metrics["label_order"], y=metrics["label_order"], color_continuous_scale=["#E4EEEA", "#A9CDB8", "#3E8E7E", "#123B36"], labels={"x":"Predicted", "y":"Actual", "color":"Reviews"}, title="Confusion matrix")
                fig.update_layout(paper_bgcolor="#E4EEEA", plot_bgcolor="#E4EEEA", font_color="#123B36")
                fig.update_layout(height=380); st.plotly_chart(fig, use_container_width=True)
            with right:
                report = info["classification_report"]
                report_df = pd.DataFrame(report).T.round(3)
                st.markdown("**Classification report**")
                st.dataframe(report_df, use_container_width=True)

elif page == "Dataset Explorer":
    st.title("Dataset explorer")
    try:
        data, source = get_dataset()
    except Exception as exc: st.error(f"Unable to load the local dataset: {exc}"); st.stop()
    a,b,c = st.columns(3)
    a.metric("Reviews", f"{len(data):,}"); b.metric("Positive", f"{(data.sentiment == 'positive').sum():,}"); c.metric("Negative", f"{(data.sentiment == 'negative').sum():,}")
    st.caption(f"Source: {source['path']} · detected columns: {source['text_column']} and {source['label_column']}")
    left,right=st.columns(2)
    with left:
        distribution = data.sentiment.value_counts().rename_axis("sentiment").reset_index(name="reviews")
        fig = px.pie(distribution, names="sentiment", values="reviews", hole=.55, color="sentiment", color_discrete_map={"positive":"#3E8E7E", "negative":"#123B36"}, title="Sentiment distribution")
        fig.update_layout(paper_bgcolor="#E4EEEA", font_color="#123B36")
        st.plotly_chart(fig, use_container_width=True)
    lengths=data.review.str.split().str.len()
    with right:
        st.metric("Average review length", f"{lengths.mean():.0f} words")
        fig = px.histogram(pd.DataFrame({"words":lengths.clip(upper=1500)}), x="words", nbins=40, title="Review length (words, capped at 1,500)", color_discrete_sequence=["#3E8E7E"])
        fig.update_layout(paper_bgcolor="#E4EEEA", plot_bgcolor="#E4EEEA", font_color="#123B36")
        st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Shortest: {lengths.min():,} words · Longest: {lengths.max():,} words")
    query=st.text_input("Search review text", placeholder="Search for a word or phrase…")
    sentiment_filter=st.multiselect("Filter sentiment", ["positive", "negative"], default=["positive", "negative"])
    filtered=data[data.sentiment.isin(sentiment_filter)]
    if query: filtered=filtered[filtered.review.str.contains(query, case=False, regex=False, na=False)]
    st.caption(f"Showing up to 100 of {len(filtered):,} matching reviews")
    st.dataframe(filtered.head(100).assign(review=filtered.head(100).review.str.slice(0,700)), use_container_width=True, hide_index=True)

elif page == "NLP & Algorithms":
    st.title("NLP & algorithms")
    topics = [
        ("Natural Language Processing", "NLP gives computers tools to work with human language: text can be cleaned, represented as features, and used to make predictions."),
        ("Sentiment analysis", "Sentiment analysis assigns an opinion label to text. Here the labels are positive and negative movie reviews."),
        ("Text preprocessing", "We lowercase text, remove HTML and punctuation noise, normalize whitespace, and retain words such as “not” and “never.” Those words can reverse a review’s meaning."),
        ("TF-IDF", "Term Frequency–Inverse Document Frequency weights words by how often they appear in a review and how informative they are across the dataset. This project uses up to 50,000 features, unigrams and bigrams, min_df=2, max_df=0.98, and sublinear term frequency."),
        ("Multinomial Naive Bayes", "Naive Bayes estimates each class’s likelihood from term counts and combines those likelihoods using Bayes’ rule. It is fast and works well with sparse text features."),
        ("Logistic Regression", "Logistic Regression learns feature weights and maps their combined score to class probabilities. Regularization helps control overfitting; the chosen model is evaluated on held-out reviews."),
        ("Precision, recall & F1", "Precision = true positives / predicted positives. Recall = true positives / actual positives. F1 is their harmonic mean, balancing both. The project reports positive-class precision, recall and F1."),
        ("Confusion matrix", "A confusion matrix compares actual and predicted labels. Its diagonal counts correct predictions; off-diagonal counts show which classes the model confuses.")]
    for title, body in topics:
        with st.expander(title, expanded=title in {"TF-IDF", "Multinomial Naive Bayes", "Logistic Regression"}): st.write(body)
    st.info("Example: “I did not enjoy the film” should retain “not”; removing it could make the remaining positive-sounding words misleading.")

elif page == "About Project":
    st.title("About the project")
    st.markdown("### Objective\nDemonstrate a complete, reproducible NLP workflow that classifies IMDb movie reviews and compares two classical machine learning algorithms.")
    left,right=st.columns(2)
    with left:
        st.markdown("### Scope\n- Binary review sentiment classification\n- Local dataset inspection and validation\n- TF-IDF feature extraction\n- Naive Bayes and Logistic Regression\n- Held-out evaluation and interactive exploration")
        st.markdown("### Dataset\nIMDb Movie Reviews. Dataset source attribution: IMDb Movie Reviews (Kaggle). This application reads the local file supplied by the project owner and does not download data.")
    with right:
        st.markdown("### Technologies\nPython · pandas · NumPy · scikit-learn · Joblib · Streamlit · Plotly · Matplotlib · Seaborn")
        st.markdown("### Workflow\nInspect local file → clean and validate labels → stratified train/test split → fit TF-IDF model pipelines → compare metrics → save artifacts → predict in the dashboard.")
    st.markdown("### Limitations and future work\nThe binary labels cannot represent mixed or nuanced opinions. Movie-domain language may not transfer to other topics. Future work could add cross-validation, calibration, multilingual data, explainability, and transformer-based comparisons.")

