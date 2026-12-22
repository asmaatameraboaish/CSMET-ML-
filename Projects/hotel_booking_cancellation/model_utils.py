from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "best_booking_model.pkl")
    encoders = joblib.load(MODEL_DIR / "encoders.pkl")
    feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    return model, encoders, feature_columns, scaler


def get_options(encoders, col_name: str, fallback: list):
    if isinstance(encoders, dict) and col_name in encoders:
        return list(encoders[col_name].classes_)
    return fallback


def predict_booking(input_data: dict):
    model, encoders, feature_columns, scaler = load_artifacts()
    df_input = pd.DataFrame([input_data])

    if isinstance(encoders, dict):
        for col, le in encoders.items():
            if col != "booking status" and col in df_input.columns:
                df_input[col] = le.transform(df_input[col])

    df_input = df_input[feature_columns]
    X_scaled = scaler.transform(df_input)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0] if hasattr(model, "predict_proba") else None

    return int(pred), prob