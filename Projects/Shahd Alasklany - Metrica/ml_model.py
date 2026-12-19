# IMPORTS

import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ==========================================
# 1. CONFIGURATION
# ==========================================
FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

DATA_PATH = Path(__file__).parent / "Mall_Customers.csv"

# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():
    # Check if the dataset exists in the project folder
    if DATA_PATH.exists():

        df = pd.read_csv(DATA_PATH)

    else:

        st.sidebar.warning("Dataset not found.")

        uploaded_file = st.sidebar.file_uploader(
            "Upload Mall Customers CSV",
            type=["csv"]
        )

        if uploaded_file is None:
            st.info("Please upload your Mall Customers dataset.")
            return None

        df = pd.read_csv(uploaded_file)

    # Check required columns

    missing_columns = [
        col for col in FEATURES if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        return None

    # Convert required features to numeric
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows with missing or invalid feature values

    original_count = len(df)

    df = df.dropna(subset=FEATURES).copy()

    removed_count = original_count - len(df)

    if df.empty:
        st.error("No valid customer records found.")
        return None

    if removed_count > 0:
        st.warning(
            f"{removed_count} invalid customer records were removed."
        )

    return df

# ==========================================
# 3. TRAIN K-MEANS MODEL
# ==========================================
def train_model(df, k=5):
    #select features used for clustering
    X = df[FEATURES].copy()

    #Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    #Train K-Means
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    cluster_labels = model.fit_predict(X_scaled)
    clustered_data = df.copy()

    clustered_data["Cluster"] = cluster_labels

    #Evaluate the model
    score = silhouette_score(
        X_scaled,
        cluster_labels
    )
# ======================================
# PCA VISUALIZATION
# ======================================
    pca = PCA(n_components=2)

    pca_results = pca.fit_transform(X_scaled)

    pca_data = pd.DataFrame(
        pca_results,
        columns=["PC1", "PC2"]
    )

    pca_data["Cluster"] = cluster_labels

    # ======================================
    # CLUSTER PROFILES
    # ======================================

    profiles = (
        clustered_data
        .groupby("Cluster")[FEATURES]
        .mean()
        .round(2)
    )

    cluster_sizes = (
        clustered_data["Cluster"]
        .value_counts()
        .sort_index()
    )

    # Return everything needed by the dashboard
    return {
        "data": clustered_data,
        "scaler": scaler,
        "model": model,
        "score": score,
        "pca": pca,
        "pca_data": pca_data,
        "profiles": profiles,
        "cluster_sizes": cluster_sizes,
        "k": k
    }

# ==========================================
# 4. PREDICT CUSTOMER SEGMENT
# ==========================================

def predict_customer(age, income, spending_score, results):

    # Prepare customer information
    customer = pd.DataFrame(
        [[age, income, spending_score]],
        columns=FEATURES
    )

    # Apply the same scaler used during training
    customer_scaled = results["scaler"].transform(customer)

    # Predict the customer's cluster
    cluster = results["model"].predict(customer_scaled)[0]

    return int(cluster)


# ==========================================
# 5. GET CLUSTER DESCRIPTION
# ==========================================

def describe_cluster(cluster_id, results):

    profiles = results["profiles"]

    cluster = profiles.loc[cluster_id]

    # Calculate average values across all customers
    overall = results["data"][FEATURES].mean()

    # Describe age
    if cluster["Age"] < overall["Age"] - 5:
        age_label = "Younger"
    elif cluster["Age"] > overall["Age"] + 5:
        age_label = "Older"
    else:
        age_label = "Middle-aged"

    # Describe income
    if cluster["Annual Income (k$)"] < overall["Annual Income (k$)"] * 0.85:
        income_label = "Low Income"
    elif cluster["Annual Income (k$)"] > overall["Annual Income (k$)"] * 1.15:
        income_label = "High Income"
    else:
        income_label = "Average Income"

    # Describe spending
    if cluster["Spending Score (1-100)"] < overall["Spending Score (1-100)"] - 10:
        spending_label = "Low Spending"
    elif cluster["Spending Score (1-100)"] > overall["Spending Score (1-100)"] + 10:
        spending_label = "High Spending"
    else:
        spending_label = "Average Spending"

    return f"{age_label}, {income_label}, {spending_label}"
