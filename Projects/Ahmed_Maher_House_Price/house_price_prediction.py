"""House Price Prediction - Linear Regression vs Random Forest Regressor
المقاييس: MAE, RMSE, R2  |  الهدف: دراسة تأثير خصائص العقار على السعر
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- 1) توليد داتا عقارات (بيانات سابقة وأسعارها) ----------
rng = np.random.default_rng(42)
N = 5000
# سعر المتر التقريبي (جنيه) حسب المنطقة
loc_price = {"New Cairo": 32000, "Sheikh Zayed": 30000, "Maadi": 28000, "Nasr City": 20000,
             "Heliopolis": 26000, "6th October": 18000, "Giza": 17000, "Mansoura": 14000,
             "Alexandria": 19000, "Tanta": 11000}
locs = rng.choice(list(loc_price), N)
area = rng.integers(60, 400, N)
bedrooms = np.clip((area / 55 + rng.normal(0, 0.6, N)).round().astype(int), 1, 7)
bathrooms = np.clip((bedrooms * 0.7 + rng.normal(0, 0.5, N)).round().astype(int), 1, 5)
floor = rng.integers(0, 15, N)
age = rng.integers(0, 40, N)
finishing = rng.choice(["Basic", "Semi", "Lux"], N, p=[.25, .45, .30])
parking = rng.integers(0, 2, N)
elevator = rng.integers(0, 2, N)
fin_mult = pd.Series(finishing).map({"Basic": .85, "Semi": 1.0, "Lux": 1.25}).values
price = (area * np.array([loc_price[l] for l in locs]) * fin_mult
         * (1 - 0.007 * age) * (1 + 0.004 * floor)
         * (1 + 0.04 * parking + 0.03 * elevator) * (1 + 0.01 * (bathrooms - 2)))
price *= rng.normal(1, 0.07, N)  # ضوضاء واقعية
df = pd.DataFrame(dict(location=locs, area_m2=area, bedrooms=bedrooms, bathrooms=bathrooms,
                       floor=floor, age_years=age, finishing=finishing,
                       parking=parking, elevator=elevator, price_egp=price.round(-3)))
df.to_csv("houses.csv", index=False)
print(df.head(), "\n", df.describe().T[["mean", "min", "max"]], "\n")

# ---------- 2) تجهيز البيانات ----------
X, y = df.drop(columns="price_egp"), df["price_egp"]
cat, num = ["location", "finishing"], [c for c in X if c not in ["location", "finishing"]]
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                          ("num", StandardScaler(), num)])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- 3) الموديلات ----------
models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)}
results, preds, fitted = [], {}, {}
for name, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)]).fit(X_tr, y_tr)
    p = pipe.predict(X_te)
    fitted[name], preds[name] = pipe, p
    results.append(dict(Model=name, MAE=mean_absolute_error(y_te, p),
                        RMSE=np.sqrt(mean_squared_error(y_te, p)), R2=r2_score(y_te, p)))
res = pd.DataFrame(results).round(3)
print(res.to_string(index=False))
res.to_csv("results.csv", index=False)

# ---------- 4) تأثير الخصائص على السعر (Feature Importance) ----------
rf = fitted["Random Forest"]
names = rf["prep"].get_feature_names_out()
imp = pd.Series(rf["model"].feature_importances_, index=names).sort_values()
imp.index = [i.split("__")[1] for i in imp.index]
imp.tail(12).plot(kind="barh", figsize=(8, 5), title="Feature Importance (Random Forest)")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()
print("\nTop features:\n", imp.sort_values(ascending=False).head(8).round(4))

# ---------- 5) Actual vs Predicted ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, (n, p) in zip(ax, preds.items()):
    a.scatter(y_te, p, s=6, alpha=.4)
    a.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r--")
    a.set_title(f"{n}  (R²={r2_score(y_te, p):.3f})"); a.set_xlabel("Actual"); a.set_ylabel("Predicted")
plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=150); plt.close()

# ---------- 6) تجربة تنبؤ لعقار جديد ----------
new = pd.DataFrame([dict(location="New Cairo", area_m2=150, bedrooms=3, bathrooms=2,
                         floor=4, age_years=5, finishing="Lux", parking=1, elevator=1)])
print("\nالسعر المتوقع لشقة 150م في التجمع:",
      f"{fitted['Random Forest'].predict(new)[0]:,.0f} EGP")
