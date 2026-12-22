import numpy as np, pandas as pd, streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.markdown("""<style>
.big{font-size:3.2rem;font-weight:800;color:#10b981;margin:0}
.card{background:#111a2e;border:1px solid #1f2b46;border-radius:14px;padding:18px}
.muted{color:#94a3b8;font-size:.9rem}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load():
    return pd.read_csv("houses.csv")

@st.cache_resource
def train(model_name):
    df = load()
    X, y = df.drop(columns="price_egp"), df["price_egp"]
    cat = ["location", "finishing"]
    num = [c for c in X if c not in cat]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                              ("num", StandardScaler(), num)])
    m = LinearRegression() if model_name == "Linear Regression" else \
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    pipe = Pipeline([("prep", prep), ("model", m)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe.fit(Xtr, ytr)
    p = pipe.predict(Xte)
    met = dict(MAE=mean_absolute_error(yte, p), RMSE=np.sqrt(mean_squared_error(yte, p)), R2=r2_score(yte, p))
    imp = None
    if model_name != "Linear Regression":
        names = [n.split("__")[1] for n in pipe["prep"].get_feature_names_out()]
        imp = pd.Series(pipe["model"].feature_importances_, index=names).sort_values(ascending=False).head(10)
    return pipe, met, imp

df = load()
st.markdown("## 🏠 House Price Predictor")
st.caption("Machine Learning project · Linear Regression & Random Forest · Streamlit")

with st.sidebar:
    st.header("Property details")
    model_name = st.radio("Model", ["Random Forest", "Linear Regression"])
    location = st.selectbox("Location", sorted(df.location.unique()))
    area = st.slider("Area (m²)", 60, 400, 150)
    bedrooms = st.slider("Bedrooms", 1, 7, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    floor = st.slider("Floor", 0, 14, 4)
    age = st.slider("Property age (years)", 0, 39, 5)
    finishing = st.selectbox("Finishing", ["Basic", "Semi", "Lux"], index=1)
    parking = st.checkbox("Parking", True)
    elevator = st.checkbox("Elevator", True)

pipe, met, imp = train(model_name)
row = pd.DataFrame([dict(location=location, area_m2=area, bedrooms=bedrooms, bathrooms=bathrooms,
                         floor=floor, age_years=age, finishing=finishing,
                         parking=int(parking), elevator=int(elevator))])
price = max(float(pipe.predict(row)[0]), 0)

c1, c2 = st.columns([1.4, 1])
with c1:
    st.markdown(f"""<div class="card"><div class="muted">Estimated price ({model_name})</div>
    <p class="big">{price:,.0f} EGP</p>
    <div class="muted">Typical error range: {max(price-met['MAE'],0):,.0f} – {price+met['MAE']:,.0f} EGP</div>
    <div class="muted">Price per m²: {price/area:,.0f} EGP</div></div>""", unsafe_allow_html=True)
with c2:
    a, b, c = st.columns(3)
    a.metric("MAE", f"{met['MAE']/1000:,.0f}K")
    b.metric("RMSE", f"{met['RMSE']/1000:,.0f}K")
    c.metric("R²", f"{met['R2']:.3f}")

st.write("")
l, r = st.columns(2)
with l:
    st.subheader("What drives the price?")
    if imp is not None:
        st.bar_chart(imp.iloc[::-1])
    else:
        st.info("Switch to Random Forest to see feature importance.")
with r:
    st.subheader("Average price by location")
    st.bar_chart(df.groupby("location").price_egp.mean().sort_values())
