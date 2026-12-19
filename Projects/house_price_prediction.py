"""مشروع التنبؤ بأسعار العقارات.

يشغّل الملف من مجلد المشروع:
    python house_price_prediction.py

المخرجات تُحفظ داخل مجلد outputs.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "house-prices.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"لم يتم العثور على {DATA_PATH.name}. ضع ملف البيانات في مجلد المشروع."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Price"]).copy()

    # Home مجرد رقم تعريفي وليس خاصية حقيقية للعقار، لذلك نستبعده.
    target = "Price"
    drop_columns = [c for c in ["Home"] if c in df.columns]
    X = df.drop(columns=[target] + drop_columns)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
    }

    results = []
    fitted_models = {}
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions),
        })
        fitted_models[name] = (pipeline, predictions)

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_pipeline, best_predictions = fitted_models[best_name]

    # رسم مقارنة الأسعار الحقيقية والمتوقعة للنموذج الأفضل.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.8, color="#1769aa")
    low = min(y_test.min(), best_predictions.min())
    high = max(y_test.max(), best_predictions.max())
    plt.plot([low, high], [low, high], "--", color="#d1495b", label="Perfect prediction")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"Actual vs Predicted Prices — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    # أهمية الخصائص من Random Forest بعد تحويل الخصائص النصية إلى One-Hot.
    rf_pipeline = fitted_models["Random Forest"][0]
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_model = rf_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.Series(rf_model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=False).head(12)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", header=["Importance"])

    plt.figure(figsize=(9, 6))
    importance.sort_values().plot(kind="barh", color="#2a9d8f")
    plt.xlabel("Importance")
    plt.title("Most Important Features — Random Forest")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
    plt.close()

    # تقرير نصي مبسط يمكن تسليمه مع المشروع.
    report = f"""تقرير مشروع التنبؤ بأسعار العقارات
====================================
عدد السجلات: {len(df)}
عدد خصائص الإدخال: {X.shape[1]}
حجم التدريب: {len(X_train)} سجل
حجم الاختبار: {len(X_test)} سجل

نتائج النماذج:
{results_df.to_string(index=False, float_format=lambda x: f'{x:,.4f}')}

أفضل نموذج حسب RMSE: {best_name}

ملاحظة: القيم المالية بنفس وحدة السعر في ملف البيانات الأصلي.
"""
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    print("تم تنفيذ المشروع بنجاح.")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"أفضل نموذج: {best_name}")
    print(f"المخرجات محفوظة في: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
