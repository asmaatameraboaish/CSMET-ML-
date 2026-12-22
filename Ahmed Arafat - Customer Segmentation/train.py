"""Train a pure-NumPy K-Means clustering model for Mall Customer Segmentation."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from prepare_data import FEATURE_COLUMNS, load_and_prepare_data

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OPTIMAL_K = 5
RANDOM_STATE = 42


def fit_scaler(X: np.ndarray) -> dict[str, np.ndarray]:
    """Compute feature means and standard deviations (StandardScaler)."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)  # avoid division by zero
    return {"mean": mean, "scale": scale}


def transform_scaler(X: np.ndarray, scaler: dict[str, np.ndarray]) -> np.ndarray:
    """Standardize features to zero mean and unit variance."""
    return (X - scaler["mean"]) / scaler["scale"]


def inverse_transform_scaler(X_scaled: np.ndarray, scaler: dict[str, np.ndarray]) -> np.ndarray:
    """Convert standardized coordinates back to original feature units."""
    return X_scaled * scaler["scale"] + scaler["mean"]


def _init_centroids_kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Initialize centroids using the k-means++ probability strategy."""
    n_samples = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=float)
    first_idx = rng.integers(0, n_samples)
    centroids[0] = X[first_idx]

    for c in range(1, k):
        # Squared distance from each point to its nearest chosen centroid
        dists = np.min(
            np.sum((X[:, None, :] - centroids[None, :c, :]) ** 2, axis=2),
            axis=1,
        )
        total = dists.sum()
        if total == 0:
            next_idx = rng.integers(0, n_samples)
        else:
            probs = dists / total
            next_idx = rng.choice(n_samples, p=probs)
        centroids[c] = X[next_idx]

    return centroids


def fit_kmeans(
    X: np.ndarray,
    n_clusters: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run K-Means with k-means++ initialization and return (centroids, labels, inertia)."""
    rng = np.random.default_rng(random_state)
    best_inertia = float("inf")
    best_centroids = np.empty((n_clusters, X.shape[1]), dtype=float)
    best_labels = np.zeros(X.shape[0], dtype=int)

    for _ in range(n_init):
        centroids = _init_centroids_kmeans_pp(X, n_clusters, rng)
        labels = np.zeros(X.shape[0], dtype=int)

        for _ in range(max_iter):
            # Assign each point to the nearest centroid
            dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists_sq, axis=1)

            # Recompute each centroid as the mean of its assigned points
            new_centroids = centroids.copy()
            for k in range(n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = X[mask].mean(axis=0)
                else:
                    # Re-seed an empty cluster with a random data point
                    new_centroids[k] = X[rng.integers(0, X.shape[0])]

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < tol:
                break

        dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)
        inertia = float(np.sum(dists_sq[np.arange(X.shape[0]), labels]))

        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids
            best_labels = labels

    return best_centroids, best_labels, best_inertia


def compute_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute the mean Silhouette Score across all samples using pure NumPy."""
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0

    # Pairwise Euclidean distance matrix
    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

    scores = np.zeros(n_samples, dtype=float)
    for i in range(n_samples):
        own_label = labels[i]
        own_mask = labels == own_label
        own_count = int(own_mask.sum())

        if own_count <= 1:
            scores[i] = 0.0
            continue

        # a(i): mean distance to other points in the same cluster
        a = dist_matrix[i, own_mask].sum() / (own_count - 1)

        # b(i): minimum mean distance to points in any other cluster
        b = float("inf")
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_mask = labels == other_label
            mean_dist = float(dist_matrix[i, other_mask].mean())
            if mean_dist < b:
                b = mean_dist

        denom = max(a, b)
        scores[i] = (b - a) / denom if denom > 0 else 0.0

    return float(scores.mean())


def map_clusters_to_segments(centers_original: np.ndarray) -> dict[int, str]:
    """Assign meaningful segment names based on each cluster centroid's position.

    Centroid columns correspond to: [Annual Income (k$), Spending Score (1-100)].
    """
    incomes = centers_original[:, 0]
    scores = centers_original[:, 1]

    income_mid = np.median(incomes)
    score_mid = np.median(scores)

    used: set[int] = set()
    mapping: dict[int, str] = {}

    def pick_closest_to(target_income: float, target_score: float) -> int:
        best_idx = -1
        best_dist = float("inf")
        for i in range(len(centers_original)):
            if i in used:
                continue
            dist = (incomes[i] - target_income) ** 2 + (scores[i] - target_score) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        used.add(best_idx)
        return best_idx

    max_i, min_i = float(incomes.max()), float(incomes.min())
    max_s, min_s = float(scores.max()), float(scores.min())

    mapping[pick_closest_to(max_i, max_s)] = "VIP / Target Customers"
    mapping[pick_closest_to(max_i, min_s)] = "Careful / Frugal Spenders"
    mapping[pick_closest_to(min_i, max_s)] = "Impulsive / Trend-Seekers"
    mapping[pick_closest_to(min_i, min_s)] = "Budget-Conscious"
    mapping[pick_closest_to(float(income_mid), float(score_mid))] = "Balanced / Standard"

    return mapping


def plot_elbow_method(X_scaled: np.ndarray, output_path: Path, max_k: int = 10) -> None:
    """Compute WCSS for k=1..max_k and save the Elbow Method chart."""
    ks = list(range(1, max_k + 1))
    wcss = []
    for k in ks:
        _, _, inertia = fit_kmeans(X_scaled, n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        wcss.append(inertia)

    plt.figure(figsize=(8, 5))
    sns.set_style("whitegrid")
    plt.plot(ks, wcss, marker="o", linewidth=2, color="#2563EB", markersize=7)
    plt.axvline(x=OPTIMAL_K, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Selected k = {OPTIMAL_K}")
    plt.title("Elbow Method for Optimal Number of Clusters (k)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Number of Clusters (k)", fontsize=11)
    plt.ylabel("WCSS (Inertia)", fontsize=11)
    plt.xticks(ks)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_clusters_2d(
    X_original: np.ndarray,
    labels: np.ndarray,
    centers_original: np.ndarray,
    segment_map: dict[int, str],
    output_path: Path,
) -> None:
    """Save a 2D scatter plot showing customer clusters and their centroids."""
    plt.figure(figsize=(9, 6))
    sns.set_style("whitegrid")

    palette = {
        "VIP / Target Customers": "#16A34A",
        "Careful / Frugal Spenders": "#2563EB",
        "Impulsive / Trend-Seekers": "#F59E0B",
        "Budget-Conscious": "#6B7280",
        "Balanced / Standard": "#9333EA",
    }

    for cluster_id, segment_name in sorted(segment_map.items(), key=lambda item: item[1]):
        mask = labels == cluster_id
        plt.scatter(
            X_original[mask, 0],
            X_original[mask, 1],
            s=65,
            alpha=0.85,
            color=palette.get(segment_name, "#374151"),
            edgecolors="white",
            linewidth=0.6,
            label=f"Cluster {cluster_id}: {segment_name}",
        )

    plt.scatter(
        centers_original[:, 0],
        centers_original[:, 1],
        s=260,
        c="#DC2626",
        marker="*",
        edgecolors="black",
        linewidth=0.9,
        zorder=5,
        label="Centroids",
    )

    plt.title("Customer Segments (K-Means, k = 5)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel(FEATURE_COLUMNS[0], fontsize=11)
    plt.ylabel(FEATURE_COLUMNS[1], fontsize=11)
    plt.legend(title="Segments", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and prepare data
    _, X = load_and_prepare_data()
    X_np = X.to_numpy(dtype=float)

    # 2. Scale features so income and spending score contribute equally to distance
    scaler = fit_scaler(X_np)
    X_scaled = transform_scaler(X_np, scaler)

    # 3. Elbow Method (WCSS)
    elbow_path = OUTPUTS_DIR / "elbow_method.png"
    plot_elbow_method(X_scaled, elbow_path, max_k=10)
    print(f"Saved Elbow Method plot to {elbow_path}")

    # 4. Train final K-Means model with k=5
    centroids_scaled, labels, inertia = fit_kmeans(
        X_scaled,
        n_clusters=OPTIMAL_K,
        n_init=10,
        random_state=RANDOM_STATE,
    )

    # 5. Evaluate with Silhouette Score
    sil_score = compute_silhouette_score(X_scaled, labels)
    print(f"\nK-Means (k={OPTIMAL_K}) Silhouette Score: {sil_score:.4f}")
    print(f"Inertia (WCSS): {inertia:.2f}")

    # 6. Map cluster IDs to human-readable segment names using unscaled centroids
    centers_original = inverse_transform_scaler(centroids_scaled, scaler)
    segment_map = map_clusters_to_segments(centers_original)

    cluster_counts = {
        segment_map[cid]: int(np.sum(labels == cid))
        for cid in range(OPTIMAL_K)
    }
    print("\nCluster distribution:")
    for cid in range(OPTIMAL_K):
        name = segment_map[cid]
        cx, cy = centers_original[cid]
        print(f"  Cluster {cid} ({name}): {cluster_counts[name]} customers | center=({cx:.1f}k$, {cy:.1f})")

    # 7. Save 2D clusters plot
    clusters_plot_path = OUTPUTS_DIR / "clusters_2d.png"
    plot_clusters_2d(X_np, labels, centers_original, segment_map, clusters_plot_path)
    print(f"\nSaved 2D clusters plot to {clusters_plot_path}")

    # 8. Save model, scaler, and metrics summary (plain dicts for clean portability)
    model_path = OUTPUTS_DIR / "kmeans_model.pkl"
    scaler_path = OUTPUTS_DIR / "scaler.pkl"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    model_artifact = {
        "n_clusters": OPTIMAL_K,
        "cluster_centers": centroids_scaled,
        "inertia": inertia,
        "feature_columns": FEATURE_COLUMNS,
    }
    scaler_artifact = {
        "mean": scaler["mean"],
        "scale": scaler["scale"],
        "feature_columns": FEATURE_COLUMNS,
    }

    joblib.dump(model_artifact, model_path)
    joblib.dump(scaler_artifact, scaler_path)

    metrics = {
        "optimal_k": OPTIMAL_K,
        "total_customers": int(len(X_np)),
        "silhouette_score": round(sil_score, 4),
        "inertia": round(inertia, 2),
        "cluster_to_segment": {str(cid): name for cid, name in segment_map.items()},
        "segment_counts": cluster_counts,
        "cluster_centers": {
            segment_map[cid]: {
                "annual_income_k": round(float(centers_original[cid, 0]), 1),
                "spending_score": round(float(centers_original[cid, 1]), 1),
            }
            for cid in range(OPTIMAL_K)
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model to {model_path}")
    print(f"Saved scaler to {scaler_path}")
    print(f"Saved metrics summary to {metrics_path}")


if __name__ == "__main__":
    main()
