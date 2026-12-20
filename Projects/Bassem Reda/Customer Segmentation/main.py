from src.config import (
    CLEAN_DATA_PATH,
    CLUSTERED_PATH,
    FEATURES,
    K_RANGE,
    N_CLUSTERS,
    SILHOUETTE_K_RANGE,
)
from src.data_loader import load_data, explore_data
from src.preprocessing import clean_data, select_features, scale_features
from src.clustering import train_kmeans, compute_inertias, compute_silhouette_scores
from src.analysis import add_clusters, summarize_clusters, name_segments
from src.visualization import (
    plot_distributions,
    plot_gender,
    plot_income_vs_spending,
    plot_correlation,
    plot_elbow,
    plot_silhouette,
    plot_clusters,
)


def main():
    # 1. Load and explore
    df = load_data()
    explore_data(df)

    # 2. Clean
    df = clean_data(df)
    df.to_csv(CLEAN_DATA_PATH, index=False)

    # 3. Visualize the data
    plot_distributions(df)
    plot_gender(df)
    plot_income_vs_spending(df)
    plot_correlation(df)

    # 4. Select features and scale
    X = select_features(df, FEATURES)
    X_scaled, scaler = scale_features(X)

    # 5. Choose K (Elbow + Silhouette)
    inertias = compute_inertias(X_scaled, K_RANGE)
    plot_elbow(K_RANGE, inertias)
    scores = compute_silhouette_scores(X_scaled, SILHOUETTE_K_RANGE)
    plot_silhouette(SILHOUETTE_K_RANGE, scores)

    # 6. Train the final model and plot clusters
    model, labels = train_kmeans(X_scaled, N_CLUSTERS)
    centers_original = scaler.inverse_transform(model.cluster_centers_)
    plot_clusters(df, labels, centers_original)

    # 7. Analyze clusters and save results
    df_clustered = add_clusters(df, labels)
    summary = summarize_clusters(df_clustered)
    summary = name_segments(summary, df_clustered)
    print("\n=== Cluster summary ===")
    print(summary.to_string())
    df_clustered.to_csv(CLUSTERED_PATH, index=False)

    print("\nDone. Figures are in outputs/figures and results in outputs/")


if __name__ == "__main__":
    main()