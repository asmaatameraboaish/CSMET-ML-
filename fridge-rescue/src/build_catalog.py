"""Build models/product_catalog.json, the lookup table the GUI uses.

For each product (COMMODITY_DESC) it stores its category, the shelf life the
model was trained with, and the typical price per unit, so the app can
pre-fill sensible values.

Usage:
    python src/build_catalog.py --data data/final_food_waste_dataset_v2.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main(data_path: str) -> None:
    df = pd.read_csv(
        data_path,
        usecols=["COMMODITY_DESC", "final_category", "estimated_shelf_life", "QUANTITY", "SALES_VALUE"],
    )
    df = df[df["QUANTITY"] > 0]
    catalog = {}
    for product, g in df.groupby("COMMODITY_DESC"):
        catalog[product] = {
            "category": g["final_category"].mode().iloc[0],
            "shelf_life": int(g["estimated_shelf_life"].median()),
            "unit_price": round(float(g["SALES_VALUE"].sum() / g["QUANTITY"].sum()), 2),
            "records": int(len(g)),
        }
    out = ROOT / "models" / "product_catalog.json"
    out.write_text(json.dumps(dict(sorted(catalog.items())), indent=2), encoding="utf-8")
    print(f"Wrote {len(catalog)} products to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "final_food_waste_dataset_v2.csv"))
    main(ap.parse_args().data)
