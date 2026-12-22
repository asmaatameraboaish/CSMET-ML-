"""Customer Segmentation ML Pipeline using K-Means Clustering.

Provides dataset loading, Elbow & Silhouette evaluation, K-Means training,
automatic business-meaningful segment labeling, artifact persistence, and
single-customer inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATASET_URL = (
    "https://raw.githubusercontent.com/NelakurthiSudheer/"
    "Mall-Customers-Segmentation/main/Dataset/Mall_Customers.csv"
)

FEATURE_SETS: dict[str, list[str]] = {
    "income_spending": ["Annual Income (k$)", "Spending Score (1-100)"],
    "age_income_spending": ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
}

# Luxury monochrome & editorial metallic tones designed for obsidian/charcoal UI
SEGMENT_COLORS = [
    "#E4E4E7",  # Platinum
    "#D4B475",  # Champagne Gold
    "#7D93AC",  # Steel Slate
    "#B98B73",  # Smoked Bronze
    "#6E9E8B",  # Titanium Sage
    "#A1A1AA",  # Brushed Silver
    "#C27D7D",  # Muted Rose
    "#8296A8",  # Ice Slate
    "#B09B78",  # Sandstone
    "#8C8A9E",  # Graphite Pewter
]


@dataclass
class SegmentationResult:
    """Container for trained model artifacts and computed analytics."""

    k: int
    feature_mode: str
    features: list[str]
    silhouette: float
    inertia: float
    df_clustered: pd.DataFrame
    centroids_original: list[dict[str, float]]
    cluster_profiles: list[dict[str, Any]]
    metrics_curve: list[dict[str, float]]
    scaler: StandardScaler
    model: KMeans


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load Mall Customers dataset from local disk or fallback URL."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(DATASET_URL)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    return df


def compute_metrics_curve(
    scaled_features: np.ndarray, k_min: int = 2, k_max: int = 10, random_state: int = 42
) -> list[dict[str, float]]:
    """Compute WCSS (inertia) and Silhouette score across a range of k values."""
    curve: list[dict[str, float]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(scaled_features)
        sil = float(silhouette_score(scaled_features, labels))
        curve.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
            }
        )
    return curve


def _describe_segment(
    avg_income: float,
    avg_spending: float,
    avg_age: float,
    global_income: float,
    global_spending: float,
    k: int,
) -> tuple[str, str, str]:
    """Assign a human-readable segment name, Arabic subtitle, and marketing strategy."""
    high_inc = avg_income >= global_income * 1.15
    low_inc = avg_income <= global_income * 0.80
    high_spend = avg_spending >= global_spending * 1.20
    low_spend = avg_spending <= global_spending * 0.80

    if k == 5:
        if high_inc and high_spend:
            return (
                "VIP / Target Champions",
                "دخل مرتفع وإنفاق مرتفع",
                "أفضل شريحة للربحية: عروض حصرية، برامج ولاء VIP، وإطلاقات المنتجات الجديدة أولاً.",
            )
        if high_inc and low_spend:
            return (
                "Careful High Earners",
                "دخل مرتفع وإنفاق منخفض",
                "لديهم قدرة شرائية عالية لكنهم حذرون: ركّز على القيمة والجودة وضمانات المنتج.",
            )
        if low_inc and high_spend:
            return (
                "Impulsive / Trend Buyers",
                "دخل منخفض وإنفاق مرتفع",
                "يتفاعلون بقوة مع الخصومات السريعة والعروض الموسمية والتقسيط الميسّر.",
            )
        if low_inc and low_spend:
            return (
                "Budget-Conscious Savers",
                "دخل منخفض وإنفاق منخفض",
                "حساسون للسعر: باقات اقتصادية، عروض التوفير، والمنتجات الأساسية.",
            )
        return (
            "Core Standard Shoppers",
            "دخل متوسط وإنفاق متوازن",
            "قاعدة العملاء الأساسية: عروض دورية متوازنة ونقاط مكافآت لرفع معدل الزيارات.",
        )

    inc_tier = "High-Income" if high_inc else ("Budget" if low_inc else "Mid-Income")
    spend_tier = "High-Spend" if high_spend else ("Low-Spend" if low_spend else "Balanced-Spend")
    age_note = "Young" if avg_age < 32 else ("Senior" if avg_age >= 48 else "Adult")
    name = f"{inc_tier} · {spend_tier}"
    subtitle = f"{age_note} (متوسط العمر {avg_age:.0f} سنة)"
    if high_inc and high_spend:
        strategy = "شريحة ذات عائد مرتفع: استهداف بعروض VIP وتجارب مخصصة."
    elif high_inc and low_spend:
        strategy = "فرصة نمو: حملات توعية بالقيمة لزيادة معدل الإنفاق."
    elif low_inc and high_spend:
        strategy = "عروض ترويجية وخصومات ذكية مع الحفاظ على هامش الربح."
    elif low_inc and low_spend:
        strategy = "عروض اقتصادية وحزم التوفير لرفع ولاء العملاء."
    else:
        strategy = "تسويق متوازن وبرامج ولاء لزيادة تكرار الشراء."
    return name, subtitle, strategy


def run_segmentation(
    k: int = 5,
    feature_mode: str = "income_spending",
    random_state: int = 42,
    save_artifacts: bool = False,
) -> SegmentationResult:
    """Train K-Means clustering on the dataset and build full segment profiles."""
    if feature_mode not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")
    if not 2 <= k <= 10:
        raise ValueError("k must be between 2 and 10")

    df = load_dataset().copy()
    features = FEATURE_SETS[feature_mode]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[features])

    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
    raw_labels = model.fit_predict(x_scaled)

    centroids_orig_matrix = scaler.inverse_transform(model.cluster_centers_)
    inc_idx = features.index("Annual Income (k$)")
    spend_idx = features.index("Spending Score (1-100)")
    order = sorted(
        range(k),
        key=lambda cid: (centroids_orig_matrix[cid, inc_idx], centroids_orig_matrix[cid, spend_idx]),
    )
    remap = {old_id: new_id for new_id, old_id in enumerate(order)}
    labels = np.array([remap[lbl] for lbl in raw_labels])

    df["Cluster"] = labels
    sil = float(silhouette_score(x_scaled, labels))
    metrics_curve = compute_metrics_curve(x_scaled, k_min=2, k_max=10, random_state=random_state)

    global_income = float(df["Annual Income (k$)"].mean())
    global_spending = float(df["Spending Score (1-100)"].mean())
    total_customers = len(df)

    centroids_original: list[dict[str, float]] = []
    cluster_profiles: list[dict[str, Any]] = []
    cluster_name_map: dict[int, str] = {}

    for new_id, old_id in enumerate(order):
        subset = df[df["Cluster"] == new_id]
        centroid_vals = {
            feat: round(float(centroids_orig_matrix[old_id, idx]), 2)
            for idx, feat in enumerate(features)
        }
        centroid_vals["cluster"] = new_id
        centroids_original.append(centroid_vals)

        avg_age = float(subset["Age"].mean())
        avg_inc = float(subset["Annual Income (k$)"].mean())
        avg_spend = float(subset["Spending Score (1-100)"].mean())
        name, subtitle, strategy = _describe_segment(
            avg_income=avg_inc,
            avg_spending=avg_spend,
            avg_age=avg_age,
            global_income=global_income,
            global_spending=global_spending,
            k=k,
        )
        cluster_name_map[new_id] = name

        gender_counts = subset["Gender"].value_counts().to_dict()
        female_cnt = int(gender_counts.get("Female", 0))
        male_cnt = int(gender_counts.get("Male", 0))

        cluster_profiles.append(
            {
                "cluster": new_id,
                "name": name,
                "subtitle": subtitle,
                "strategy": strategy,
                "color": SEGMENT_COLORS[new_id % len(SEGMENT_COLORS)],
                "count": int(len(subset)),
                "share_pct": round(len(subset) / total_customers * 100, 1),
                "avg_age": round(avg_age, 1),
                "avg_income": round(avg_inc, 1),
                "avg_spending": round(avg_spend, 1),
                "min_income": int(subset["Annual Income (k$)"].min()),
                "max_income": int(subset["Annual Income (k$)"].max()),
                "min_spending": int(subset["Spending Score (1-100)"].min()),
                "max_spending": int(subset["Spending Score (1-100)"].max()),
                "female_count": female_cnt,
                "male_count": male_cnt,
                "centroid": centroid_vals,
            }
        )

    df["Segment"] = df["Cluster"].map(cluster_name_map)

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "scaler": scaler,
                "remap": remap,
                "features": features,
                "feature_mode": feature_mode,
                "k": k,
                "profiles": cluster_profiles,
            },
            ARTIFACTS_DIR / "segmentation_bundle.joblib",
        )

    return SegmentationResult(
        k=k,
        feature_mode=feature_mode,
        features=features,
        silhouette=round(sil, 4),
        inertia=round(float(model.inertia_), 2),
        df_clustered=df,
        centroids_original=centroids_original,
        cluster_profiles=cluster_profiles,
        metrics_curve=metrics_curve,
        scaler=scaler,
        model=model,
    )


def predict_customer_segment(
    result: SegmentationResult,
    age: float,
    annual_income: float,
    spending_score: float,
) -> dict[str, Any]:
    """Predict the cluster and distance breakdown for a single customer."""
    feature_values = {
        "Age": float(age),
        "Annual Income (k$)": float(annual_income),
        "Spending Score (1-100)": float(spending_score),
    }
    row_df = pd.DataFrame([[feature_values[f] for f in result.features]], columns=result.features)
    x_scaled = result.scaler.transform(row_df)

    profile_by_id = {p["cluster"]: p for p in result.cluster_profiles}
    centroid_rows = pd.DataFrame(
        [[profile_by_id[cid]["centroid"][f] for f in result.features] for cid in range(result.k)],
        columns=result.features,
    )
    centroids_scaled = result.scaler.transform(centroid_rows)
    dists = np.linalg.norm(centroids_scaled - x_scaled[0], axis=1)

    best_cluster = int(np.argmin(dists))
    best_profile = profile_by_id[best_cluster]

    inv = np.exp(-dists * 1.5)
    probs = inv / inv.sum()

    distance_breakdown = [
        {
            "cluster": cid,
            "name": profile_by_id[cid]["name"],
            "color": profile_by_id[cid]["color"],
            "distance": round(float(dists[cid]), 3),
            "affinity_pct": round(float(probs[cid] * 100), 1),
        }
        for cid in range(result.k)
    ]
    distance_breakdown.sort(key=lambda item: item["distance"])

    return {
        "predicted_cluster": best_cluster,
        "segment_name": best_profile["name"],
        "subtitle": best_profile["subtitle"],
        "strategy": best_profile["strategy"],
        "color": best_profile["color"],
        "confidence_pct": round(float(probs[best_cluster] * 100), 1),
        "input": {
            "age": age,
            "annual_income": annual_income,
            "spending_score": spending_score,
        },
        "distance_breakdown": distance_breakdown,
    }


if __name__ == "__main__":
    res = run_segmentation(k=5, feature_mode="income_spending", save_artifacts=True)
    print(f"Trained KMeans (k={res.k}, mode={res.feature_mode})")
    print(f"Silhouette Score: {res.silhouette} | Inertia: {res.inertia}")
    for p in res.cluster_profiles:
        print(
            f"  Cluster {p['cluster']} [{p['name']}]: n={p['count']} ({p['share_pct']}%), "
            f"Avg Income=${p['avg_income']}k, Avg Spending={p['avg_spending']}, Avg Age={p['avg_age']}"
        )
