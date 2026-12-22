"""Streamlit web app for Mall Customer Segmentation using K-Means Clustering."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import SEGMENT_INFO, predict_customer

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
ELBOW_PLOT_PATH = OUTPUTS_DIR / "elbow_method.png"
CLUSTERS_PLOT_PATH = OUTPUTS_DIR / "clusters_2d.png"


st.set_page_config(
    page_title="Customer Segmentation (K-Means)",
    page_icon="🛍️",
    layout="wide",
)


def load_metrics() -> dict | None:
    """Load saved training metrics if available."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.title("Customer Segmentation using K-Means Clustering")
    st.markdown(
        "This app groups mall customers into **5 distinct behavioral segments** based on their "
        "**Annual Income (k$)** and **Spending Score (1-100)** so marketing teams can design "
        "targeted, effective campaigns."
    )

    metrics = load_metrics()
    if metrics is None:
        st.warning(
            "Trained model artifacts were not found in `outputs/`. "
            "Run `python train.py` in your terminal first, then refresh this page."
        )
        return

    # --- Sidebar: Interactive Prediction Input ---
    st.sidebar.header("Predict a Customer Segment")
    st.sidebar.write("Enter a customer's details below and click **Predict Segment**.")

    annual_income = st.sidebar.number_input(
        "Annual Income (k$)",
        min_value=1,
        max_value=200,
        value=65,
        step=1,
        help="Customer's estimated annual income in thousands of dollars.",
    )
    spending_score = st.sidebar.slider(
        "Spending Score (1-100)",
        min_value=1,
        max_value=100,
        value=50,
        step=1,
        help="Score assigned by the mall based on customer spending behavior.",
    )
    predict_clicked = st.sidebar.button("Predict Segment", type="primary", use_container_width=True)

    if predict_clicked:
        result = predict_customer(annual_income=annual_income, spending_score=spending_score)
        st.subheader("Prediction Result")
        col_res1, col_res2 = st.columns([1, 2])
        with col_res1:
            st.metric("Predicted Segment", result["segment_name"])
            st.caption(f"Cluster ID: {result['cluster_id']} | Input: ${annual_income}k income, {spending_score} score")
        with col_res2:
            st.info(f"**Description:** {result['description']}")
            st.success(f"**Marketing Recommendation:** {result['recommendation']}")
        st.divider()

    # --- Model Metrics Row ---
    st.subheader("Model Performance & Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette Score", f"{metrics['silhouette_score']:.4f}")
    m2.metric("Number of Clusters (k)", metrics["optimal_k"])
    m3.metric("Total Customers", metrics["total_customers"])
    m4.metric("Inertia (WCSS)", f"{metrics['inertia']:.2f}")

    # --- Evaluation Charts ---
    st.subheader("Clustering Visualizations")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("**Elbow Method (WCSS)**")
        if ELBOW_PLOT_PATH.exists():
            st.image(str(ELBOW_PLOT_PATH), use_container_width=True)
        else:
            st.info("`outputs/elbow_method.png` not found.")

    with chart_col2:
        st.markdown("**Customer Clusters (2D)**")
        if CLUSTERS_PLOT_PATH.exists():
            st.image(str(CLUSTERS_PLOT_PATH), use_container_width=True)
        else:
            st.info("`outputs/clusters_2d.png` not found.")

    # --- Plain-English Segment Summary Table ---
    st.subheader("Customer Segments Summary")
    counts = metrics.get("segment_counts", {})
    centers = metrics.get("cluster_centers", {})

    rows = []
    for name, info in SEGMENT_INFO.items():
        center = centers.get(name, {})
        rows.append(
            {
                "Segment": name,
                "Customers": counts.get(name, "—"),
                "Avg Income (k$)": center.get("annual_income_k", "—"),
                "Avg Spending Score": center.get("spending_score", "—"),
                "Description": info["description"],
                "Marketing Recommendation": info["recommendation"],
            }
        )

    summary_df = pd.DataFrame(rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
