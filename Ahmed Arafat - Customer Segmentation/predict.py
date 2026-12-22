"""Prediction helpers for assigning new customers to a learned segment."""

import json
from pathlib import Path

import joblib
import numpy as np

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_PATH = OUTPUTS_DIR / "kmeans_model.pkl"
SCALER_PATH = OUTPUTS_DIR / "scaler.pkl"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

# Plain-English descriptions and marketing recommendations for each segment
SEGMENT_INFO = {
    "VIP / Target Customers": {
        "description": "High annual income and high spending score. These are your most valuable and engaged shoppers.",
        "recommendation": "Offer exclusive loyalty perks, early access to new collections, and personalized VIP concierge service to maximize retention.",
    },
    "Careful / Frugal Spenders": {
        "description": "High annual income but low spending score. They can afford premium items but choose carefully before buying.",
        "recommendation": "Highlight product quality, durability, and clear value propositions. Use targeted trust-building campaigns and curated recommendations.",
    },
    "Impulsive / Trend-Seekers": {
        "description": "Lower annual income but high spending score. They love shopping and respond strongly to exciting offers.",
        "recommendation": "Promote flash sales, limited-time bundles, trendy arrivals, and flexible payment options through social media.",
    },
    "Budget-Conscious": {
        "description": "Lower annual income and low spending score. They are price-sensitive and prioritize essentials.",
        "recommendation": "Focus on discount coupons, seasonal clearance events, loyalty cashback, and affordable value packs.",
    },
    "Balanced / Standard": {
        "description": "Moderate annual income and moderate spending score. They represent the steady core customer base.",
        "recommendation": "Keep them engaged with regular seasonal promotions, cross-sell suggestions, and straightforward rewards programs.",
    },
}


def load_artifacts():
    """Load the saved K-Means model, scaler, and cluster-to-segment mapping."""
    if not (MODEL_PATH.exists() and SCALER_PATH.exists() and METRICS_PATH.exists()):
        raise FileNotFoundError(
            "Model artifacts not found in outputs/. Please run 'python train.py' first."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, scaler, metrics


def predict_customer(annual_income: float, spending_score: float) -> dict:
    """Predict the customer segment for a given Annual Income (k$) and Spending Score (1-100)."""
    model, scaler, metrics = load_artifacts()

    # Standardize input using the saved mean and scale
    point = np.array([[float(annual_income), float(spending_score)]], dtype=float)
    point_scaled = (point - scaler["mean"]) / scaler["scale"]

    # Assign to the nearest cluster centroid using Euclidean distance
    centroids = model["cluster_centers"]
    dists_sq = np.sum((centroids - point_scaled) ** 2, axis=1)
    cluster_id = int(np.argmin(dists_sq))

    segment_name = metrics["cluster_to_segment"].get(str(cluster_id), f"Cluster {cluster_id}")
    info = SEGMENT_INFO.get(
        segment_name,
        {
            "description": "Customer grouped based on similar income and spending patterns.",
            "recommendation": "Monitor purchasing behavior and tailor offers over time.",
        },
    )

    return {
        "cluster_id": cluster_id,
        "segment_name": segment_name,
        "description": info["description"],
        "recommendation": info["recommendation"],
    }


if __name__ == "__main__":
    sample = predict_customer(annual_income=85, spending_score=82)
    print(f"Predicted Cluster: {sample['cluster_id']} ({sample['segment_name']})")
    print(f"Description: {sample['description']}")
    print(f"Recommendation: {sample['recommendation']}")
