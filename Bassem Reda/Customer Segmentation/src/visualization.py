import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid")


def _save(fig_name):
    """Save the current figure into outputs/figures and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fig_name, dpi=150)
    plt.close()


def plot_distributions(df):
    """Histograms for Age, Income and SpendingScore."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["Age", "Income", "SpendingScore"]):
        sns.histplot(df[col], bins=15, kde=True, ax=ax)
        ax.set_title(f"Distribution of {col}")
    _save("01_distributions.png")


def plot_gender(df):
    """Bar chart of customers count by gender."""
    sns.countplot(data=df, x="Gender")
    plt.title("Customers by Gender")
    _save("02_gender_count.png")


def plot_income_vs_spending(df):
    """Scatter plot of Income vs SpendingScore."""
    sns.scatterplot(data=df, x="Income", y="SpendingScore")
    plt.title("Annual Income vs Spending Score")
    plt.xlabel("Annual Income (k$)")
    _save("03_income_vs_spending.png")


def plot_correlation(df):
    """Heatmap of correlations between numeric columns."""
    corr = df[["Age", "Income", "SpendingScore"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    _save("04_correlation.png")

def plot_elbow(k_range, inertias):
    """Line plot of inertia vs number of clusters (Elbow Method)."""
    plt.figure(figsize=(7, 4))
    plt.plot(list(k_range), inertias, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_range))
    _save("05_elbow.png")


def plot_silhouette(k_range, scores):
    """Line plot of silhouette score vs number of clusters."""
    plt.figure(figsize=(7, 4))
    plt.plot(list(k_range), scores, marker="o", color="green")
    plt.title("Silhouette Score for Different K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score")
    plt.xticks(list(k_range))
    _save("06_silhouette.png")


def plot_clusters(df, labels, centers_original):
    """Scatter plot of customers colored by cluster, with centroids."""
    plot_df = df.copy()
    plot_df["Cluster"] = labels

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=plot_df,
        x="Income",
        y="SpendingScore",
        hue="Cluster",
        palette="tab10",
        s=60,
    )
    plt.scatter(
        centers_original[:, 0],
        centers_original[:, 1],
        c="black",
        marker="X",
        s=250,
        label="Centroids",
    )
    plt.title("Customer Segments (K-Means, K = 5)")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.legend(title="Cluster")
    _save("07_clusters.png")