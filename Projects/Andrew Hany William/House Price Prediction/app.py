import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

features = ["Avg. Area Income", "Avg. Area House Age", "Avg. Area Number of Rooms",
            "Avg. Area Number of Bedrooms", "Area Population"]



@st.cache_resource
def train():
    df = pd.read_csv("Housing.csv").drop_duplicates()
    X, y = df[features], df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model, X


model, X = train()

st.title("House Price Prediction")


values = []
for col in features:
    values.append(st.number_input(col, value=float(X[col].mean())))


if st.button("Predict price"):
    new = pd.DataFrame([values], columns=features)
    price = model.predict(new)[0]
    st.success(f"Predicted price: ${price:,.0f}")