"""Score grocery items with the saved Fridge Rescue model.

Usage:
    python src/predict.py
"""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fridge_rescue_model.pkl"

RECOMMENDATIONS = {
    "High": "Use First - High Priority",
    "Medium": "Use Soon - Medium Priority",
    "Low": "Normal Priority",
}
PRIORITY = {"High": 1, "Medium": 2, "Low": 3}


def generate_recommendations(items: list[dict], model) -> pd.DataFrame:
    """Predict waste risk per item and sort so the most urgent come first."""
    df = pd.DataFrame(items)
    df["Predicted Risk"] = model.predict(df)
    df["Recommendation"] = df["Predicted Risk"].map(RECOMMENDATIONS)
    return (
        df.assign(_p=df["Predicted Risk"].map(PRIORITY))
        .sort_values("_p")
        .drop(columns="_p")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    demo = [
        {"QUANTITY": 5, "SALES_VALUE": 5.15, "estimated_shelf_life": 6,
         "COMMODITY_DESC": "milk", "final_category": "dairy"},
        {"QUANTITY": 1, "SALES_VALUE": 2.00, "estimated_shelf_life": 30,
         "COMMODITY_DESC": "soft drinks", "final_category": "beverage"},
        {"QUANTITY": 2, "SALES_VALUE": 3.50, "estimated_shelf_life": 7,
         "COMMODITY_DESC": "fresh food", "final_category": "vegetable"},
    ]
    print(generate_recommendations(demo, model).to_string(index=False))
