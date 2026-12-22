
# ==========================================
# IMPORTS
# ==========================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ml_model import (
    predict_customer,
    describe_cluster,
    FEATURES
)


# ==========================================
# 1. DESIGN CONFIGURATION
# ==========================================

sns.set_theme(style="whitegrid")

PRIMARY_COLOR = "#7561D9"
TEXT_COLOR = "#20243B"
MUTED_COLOR = "#85899C"


# ==========================================
# 2. REUSABLE UI COMPONENTS
# ==========================================

def page_header(title, subtitle):

    st.markdown(
        f"""
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, subtitle=None):

    st.markdown(
        f"""
        <h3 style="color:{TEXT_COLOR};margin-bottom:5px;">
            {title}
        </h3>
        """,
        unsafe_allow_html=True
    )

    if subtitle:
        st.caption(subtitle)


def get_cluster_colors(k):

    palette = sns.color_palette("husl", k)

    return {
        i: palette[i]
        for i in range(k)
    }


# ==========================================
# 3. OVERVIEW PAGE
# ==========================================

def show_overview(df, results):

    page_header(
        "Customer Overview",
        "Understand your customers and discover meaningful patterns."
    )

    clustered_data = results["data"]

    # ------------------------------
    # KEY METRICS
    # ------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "TOTAL CUSTOMERS",
            f"{len(df):,}",
            "Valid customer records"
        )

    with col2:
        metric_card(
            "CUSTOMER SEGMENTS",
            results["k"],
            "Discovered by K-Means"
        )

    with col3:
        metric_card(
            "AVERAGE INCOME",
            f"${df['Annual Income (k$)'].mean():.1f}k",
            "Annual income"
        )

    with col4:
        metric_card(
            "SILHOUETTE SCORE",
            f"{results['score']:.3f}",
            "Clustering evaluation"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------
    # CHARTS
    # ------------------------------

    left, right = st.columns(2)

    with left:

        section_title(
            "Customer Distribution",
            "Number of customers in each discovered segment."
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        sizes = results["cluster_sizes"]

        colors = get_cluster_colors(results["k"])

        ax.bar(
            sizes.index.astype(str),
            sizes.values,
            color=[colors[i] for i in sizes.index],
            width=0.6
        )

        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of Customers")
        ax.set_title("Customers per Segment", color=TEXT_COLOR)

        sns.despine()

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        section_title(
            "Income vs Spending",
            "Explore how customer income relates to spending behavior."
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.scatterplot(
            data=clustered_data,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            hue="Cluster",
            palette=get_cluster_colors(results["k"]),
            s=75,
            alpha=0.8,
            ax=ax
        )

        ax.set_title("Customer Behavior", color=TEXT_COLOR)
        ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1))

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ------------------------------
    # CLUSTER SUMMARY
    # ------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    section_title(
        "Segment Summary",
        "A quick look at the average characteristics of each segment."
    )

    profile = results["profiles"].copy()

    profile.insert(
        0,
        "Customers",
        results["cluster_sizes"]
    )

    st.dataframe(
        profile,
        use_container_width=True
    )


# ==========================================
# 4. CUSTOMER SEGMENTS PAGE
# ==========================================

def show_segments(df, results):

    page_header(
        "Customer Segments",
        "Explore the different customer groups discovered by K-Means."
    )

    clustered_data = results["data"]

    # ------------------------------
    # SEGMENT SELECTOR
    # ------------------------------

    selected_cluster = st.selectbox(
        "Select a customer segment",
        options=sorted(clustered_data["Cluster"].unique()),
        format_func=lambda x: f"Segment {x + 1}"
    )

    segment_data = clustered_data[
        clustered_data["Cluster"] == selected_cluster
    ]

    profile = results["profiles"].loc[selected_cluster]

    description = describe_cluster(
        selected_cluster,
        results
    )

    # ------------------------------
    # SEGMENT METRICS
    # ------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "CUSTOMERS",
            len(segment_data),
            "Customers in this segment"
        )

    with col2:
        metric_card(
            "AVERAGE AGE",
            f"{profile['Age']:.1f}",
            "Years old"
        )

    with col3:
        metric_card(
            "AVERAGE INCOME",
            f"${profile['Annual Income (k$)']:.1f}k",
            "Annual income"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------
    # SEGMENT DESCRIPTION
    # ------------------------------

    st.markdown(
        f"""
        <div class="content-card">
            <div style="color:{MUTED_COLOR};font-size:12px;">
                CUSTOMER PROFILE
            </div>
            <h3 style="color:{TEXT_COLOR};">
                Segment {selected_cluster + 1}
            </h3>
            <p style="color:{PRIMARY_COLOR};font-weight:600;">
                {description}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------
    # CUSTOMER SCATTER PLOT
    # ------------------------------

    section_title(
        "Segment Visualization",
        "See where this segment sits in the income and spending space."
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=clustered_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette=get_cluster_colors(results["k"]),
        alpha=0.65,
        s=65,
        ax=ax
    )

    sns.scatterplot(
        data=segment_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="#20243B",
        marker="X",
        s=150,
        label="Selected Segment",
        ax=ax
    )

    ax.set_title(
        f"Segment {selected_cluster + 1} in Customer Space",
        color=TEXT_COLOR
    )

    ax.legend(bbox_to_anchor=(1.02, 1))

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ------------------------------
    # SEGMENT CUSTOMER TABLE
    # ------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    section_title(
        "Customers in This Segment",
        "View the records belonging to the selected segment."
    )

    st.dataframe(
        segment_data,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 5. CUSTOMER PREDICTION PAGE
# ==========================================

def show_prediction(df, results):

    page_header(
        "Customer Prediction",
        "Enter customer information to discover their segment."
    )

    st.markdown(
        """
        <div class="content-card">
            <h3 style="color:#20243B;margin-top:0;">
                Customer Information
            </h3>
            <p style="color:#85899C;font-size:13px;">
                Adjust the values below to predict the customer's
                segment using the trained K-Means model.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------
    # INPUTS
    # ------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.slider(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30
        )

    with col2:

        income = st.slider(
            "Annual Income (k$)",
            min_value=0,
            max_value=200,
            value=50
        )

    with col3:

        spending = st.slider(
            "Spending Score",
            min_value=1,
            max_value=100,
            value=50
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------
    # PREDICTION BUTTON
    # ------------------------------

    if st.button(
        "Predict Customer Segment",
        use_container_width=True
    ):

        cluster = predict_customer(
            age,
            income,
            spending,
            results
        )

        description = describe_cluster(
            cluster,
            results
        )

        cluster_size = results["cluster_sizes"].loc[cluster]

        st.markdown("<br>", unsafe_allow_html=True)

        st.success(
            f"Customer belongs to Segment {cluster + 1}!"
        )

        col1, col2 = st.columns(2)

        with col1:
            metric_card(
                "PREDICTED SEGMENT",
                f"Segment {cluster + 1}",
                description
            )

        with col2:
            metric_card(
                "EXISTING CUSTOMERS",
                cluster_size,
                "Customers in this segment"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        section_title("Customer Position")

        pca = results["pca"]

        customer = pd.DataFrame(
            [[age, income, spending]],
            columns=FEATURES
        )

        customer_scaled = results["scaler"].transform(customer)

        customer_pca = pca.transform(customer_scaled)

        pca_data = results["pca_data"]

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=pca_data,
            x="PC1",
            y="PC2",
            hue="Cluster",
            palette=get_cluster_colors(results["k"]),
            s=55,
            alpha=0.65,
            ax=ax
        )

        ax.scatter(
            customer_pca[0, 0],
            customer_pca[0, 1],
            color="#20243B",
            marker="X",
            s=220,
            label="New Customer",
            zorder=5
        )

        ax.set_title(
            "New Customer Compared to Existing Customers",
            color=TEXT_COLOR
        )

        ax.legend(bbox_to_anchor=(1.02, 1))

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ==========================================
# 6. DATA EXPLORER PAGE
# ==========================================

def show_data_explorer(df):

    page_header(
        "Data Explorer",
        "Inspect, search, and explore your customer dataset."
    )

    # ------------------------------
    # DATASET METRICS
    # ------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "TOTAL RECORDS",
            len(df),
            "Customer records"
        )

    with col2:
        metric_card(
            "TOTAL FEATURES",
            len(df.columns),
            "Dataset columns"
        )

    with col3:
        metric_card(
            "MISSING VALUES",
            int(df.isnull().sum().sum()),
            "Across all columns"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------
    # SEARCH
    # ------------------------------

    section_title(
        "Customer Records",
        "Search and filter your dataset."
    )

    search = st.text_input(
        "Search Customer ID",
        placeholder="Enter a customer ID..."
    )

    display_df = df.copy()

    if search and "CustomerID" in display_df.columns:

        display_df = display_df[
            display_df["CustomerID"]
            .astype(str)
            .str.contains(search, case=False, na=False)
        ]

    # ------------------------------
    # DATA TABLE
    # ------------------------------

    st.caption(f"Showing {len(display_df)} records")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------
    # DOWNLOAD
    # ------------------------------

    st.download_button(
        label="Download Dataset",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="mall_customers.csv",
        mime="text/csv"
    )

    # ------------------------------
    # DATA SUMMARY
    # ------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    section_title(
        "Statistical Summary",
        "Basic statistics for your numerical features."
    )

    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )
