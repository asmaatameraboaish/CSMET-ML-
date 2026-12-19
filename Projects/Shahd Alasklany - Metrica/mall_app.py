from pathlib import Path

import streamlit as st
import pandas as pd

#import our project modules
from pages import(
    show_overview,
    show_segments,
    show_prediction,
    show_data_explorer
)

from ml_model import load_data, train_model

#===========================
#1. PAGE CONFIGRATION
#===========================

st.set_page_config(
    page_title="Metrica | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ==========================================
# 2. LOAD CSS
# ==========================================
def load_css():

    css_file = Path(__file__).parent / "styles" / "style.css"

    with open(css_file, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

# ==========================================
# 2. LOAD DATA
# ==========================================

df = load_data()

if df is None:
    st.stop()

# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-icon">✦</span> Metrica
        </div>
        <div class="brand-caption">
             CUSTOMER INTELLIGENCE
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nav-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Customer Segments",
            "Customer Prediction",
            "Data Explorer"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")

    st.markdown(
        '<div class="nav-label">DATASET INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.caption(f"👥 {len(df)} valid customers")
    st.caption("🧠 K-Means Clustering")

# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================
k = 5

model_results = train_model(df, k)

# ==========================================
# 6. DISPLAY SELECTED PAGE
# ==========================================
if page == "Overview":
    show_overview(df, model_results)

elif page == "Customer Segments":
    show_segments(df, model_results)

elif page == "Customer Prediction":
    show_prediction(df, model_results)

elif page == "Data Explorer":
    show_data_explorer(df)
    