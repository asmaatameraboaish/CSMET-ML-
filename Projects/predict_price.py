"""استخدام نموذج AI المحفوظ للتنبؤ بسعر عقار جديد.

مثال:
python predict_price.py --sqft 2000 --bedrooms 3 --bathrooms 2 --offers 2 --brick No --neighborhood East
"""
from pathlib import Path
import argparse
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "house_price_model.joblib"


def main():
    parser = argparse.ArgumentParser(description="التنبؤ بسعر عقار")
    parser.add_argument("--sqft", type=float, required=True, help="مساحة العقار")
    parser.add_argument("--bedrooms", type=float, required=True, help="عدد غرف النوم")
    parser.add_argument("--bathrooms", type=float, required=True, help="عدد الحمامات")
    parser.add_argument("--offers", type=float, required=True, help="عدد العروض")
    parser.add_argument("--brick", choices=["Yes", "No"], required=True)
    parser.add_argument("--neighborhood", choices=["East", "North", "West"], required=True)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("النموذج غير موجود. شغّل train_model.py أولًا.")

    model = joblib.load(MODEL_PATH)
    new_house = pd.DataFrame([{
        "SqFt": args.sqft,
        "Bedrooms": args.bedrooms,
        "Bathrooms": args.bathrooms,
        "Offers": args.offers,
        "Brick": args.brick,
        "Neighborhood": args.neighborhood,
    }])
    prediction = float(model.predict(new_house)[0])
    print(f"السعر المتوقع للعقار: {prediction:,.2f}")


if __name__ == "__main__":
    main()
