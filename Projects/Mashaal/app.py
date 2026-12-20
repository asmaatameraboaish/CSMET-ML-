import pandas as pd
import streamlit as st

from model_utils import load_data, load_model

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🩺", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    return load_data()


pipe, metrics = get_model()
df, X, y = get_data()
FEATURES = metrics["features"]

st.title("🩺 Breast Cancer Prediction")
st.caption(
    "Logistic Regression trained on the Breast Cancer Wisconsin (Diagnostic) dataset. "
    "Educational project, not a medical diagnosis."
)

c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
c2.metric("Training samples", int(len(X) * 0.8))
c3.metric("Features", len(FEATURES))


def show_result(row: pd.DataFrame):
    proba = pipe.predict_proba(row)[0]
    pred = int(proba[1] >= 0.5)
    if pred == 1:
        st.error(f"### Malignant (خبيث)\nConfidence: {proba[1]:.1%}")
    else:
        st.success(f"### Benign (حميد)\nConfidence: {proba[0]:.1%}")
    st.progress(float(proba[1]), text=f"Probability of Malignant: {proba[1]:.1%}")


tab1, tab2, tab3 = st.tabs(["✍️ Single patient", "📂 Batch (CSV)", "📊 Model info"])

# ---------------- Tab 1: single patient ----------------
with tab1:
    st.write("Load a sample from the dataset or type the values yourself.")

    col_a, col_b, col_c = st.columns(3)
    sample_choice = None
    if col_a.button("Load a Malignant sample"):
        sample_choice = X[y == 1].iloc[0]
    if col_b.button("Load a Benign sample"):
        sample_choice = X[y == 0].iloc[0]
    if col_c.button("Reset to dataset average"):
        sample_choice = X.mean()

    if sample_choice is not None:
        for f in FEATURES:
            st.session_state[f"in_{f}"] = float(sample_choice[f])

    groups = {
        "Mean values": [f for f in FEATURES if f.endswith("_mean")],
        "Standard error": [f for f in FEATURES if f.endswith("_se")],
        "Worst values": [f for f in FEATURES if f.endswith("_worst")],
    }

    values = {}
    for title, feats in groups.items():
        with st.expander(title, expanded=(title == "Mean values")):
            cols = st.columns(5)
            for i, f in enumerate(feats):
                key = f"in_{f}"
                if key not in st.session_state:
                    st.session_state[key] = float(X[f].mean())
                values[f] = cols[i % 5].number_input(
                    f, key=key, format="%.5f", min_value=0.0
                )

    if st.button("🔍 Predict", type="primary"):
        show_result(pd.DataFrame([values], columns=FEATURES))

# ---------------- Tab 2: batch ----------------
with tab2:
    st.write(
        "Upload a CSV with the 30 feature columns "
        "(extra columns like `id`, `diagnosis` are ignored)."
    )
    st.download_button(
        "Download CSV template",
        X.head(5).to_csv(index=False),
        "template.csv",
        "text/csv",
    )
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            feats = data[FEATURES]
            proba = pipe.predict_proba(feats)[:, 1]
            out = data.copy()
            out["prediction"] = ["Malignant" if p >= 0.5 else "Benign" for p in proba]
            out["malignant_probability"] = proba.round(4)
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download results", out.to_csv(index=False), "predictions.csv", "text/csv"
            )

# ---------------- Tab 3: model info ----------------
with tab3:
    cm = metrics["confusion_matrix"]
    st.subheader("Confusion matrix (test set)")
    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual Benign", "Actual Malignant"],
            columns=["Pred Benign", "Pred Malignant"],
        )
    )
    st.subheader("Most influential features")
    coefs = pd.Series(pipe[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
    st.bar_chart(coefs.head(10))
    st.subheader("Dataset preview")
    st.dataframe(df.drop(columns=["Unnamed: 32"], errors="ignore").head(20))
