import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import RANDOM_STATE


def train_kmeans(X_scaled, n_clusters):
    """Train a K-Means model and return it with the cluster labels."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X_scaled)

    print(f"\n=== K-Means trained with K = {n_clusters} ===")
    print(f"Inertia: {model.inertia_:.2f}")

    print("\n=== Customers per cluster ===")
    cluster_ids, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(cluster_ids, counts):
        print(f"Cluster {cluster_id}: {count} customers")

    print("\n=== Centroids (scaled values) ===")
    print(np.round(model.cluster_centers_, 2))
    return model, labels


def compute_inertias(X_scaled, k_range):
    """Train K-Means for each K and return the list of inertias."""
    inertias = []
    for k in k_range:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        model.fit(X_scaled)
        inertias.append(model.inertia_)

    print("\n=== Inertia for each K ===")
    for k, inertia in zip(k_range, inertias):
        print(f"K = {k}: {inertia:.2f}")
    return inertias


def compute_silhouette_scores(X_scaled, k_range):
    """Train K-Means for each K and return the silhouette scores."""
    scores = []
    for k in k_range:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        scores.append(silhouette_score(X_scaled, labels))

    print("\n=== Silhouette score for each K ===")
    for k, score in zip(k_range, scores):
        print(f"K = {k}: {score:.3f}")

    best_k = list(k_range)[int(np.argmax(scores))]
    print(f"\nBest K by silhouette: {best_k}")
    return scores