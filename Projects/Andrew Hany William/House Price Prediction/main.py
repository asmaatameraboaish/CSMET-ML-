import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid")
os.makedirs("visualizations", exist_ok=True)
os.makedirs("results", exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"visualizations/{name}", dpi=150)
    plt.close()



df = pd.read_csv("Housing.csv")
print("Shape:", df.shape)
print(df.describe().round(2))
print("Missing values:", df.isnull().sum().sum(), "| Duplicates:", df.duplicated().sum())


df = df.drop_duplicates()
features = ["Avg. Area Income", "Avg. Area House Age", "Avg. Area Number of Rooms",
            "Avg. Area Number of Bedrooms", "Area Population"]
target = "Price"                  # (Address is text and is not used)
df[features + [target]] = df[features + [target]].fillna(df[features + [target]].median())


plt.figure(figsize=(8, 5))
sns.histplot(df[target], bins=30, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Price")
plt.ylabel("Number of Houses")
save("01_price_distribution.png")

plt.figure(figsize=(9, 7))
sns.heatmap(df[features + [target]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
save("02_correlation_heatmap.png")

scatter_plots = {"Avg. Area Income": "03_income_vs_price.png",
                 "Avg. Area House Age": "04_house_age_vs_price.png",
                 "Avg. Area Number of Rooms": "05_rooms_vs_price.png"}
for col, file_name in scatter_plots.items():
    plt.figure(figsize=(8, 5))
    sns.regplot(x=col, y=target, data=df, scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    plt.title(f"{col} vs House Price")
    plt.xlabel(col)
    plt.ylabel("Price")
    save(file_name)


X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)       # fit on training data only
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)


lr = LinearRegression().fit(X_train_s, y_train)
rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train, y_train)
pred = {"Linear Regression": lr.predict(X_test_s), "Random Forest": rf.predict(X_test)}

rows = []
for name, p in pred.items():
    rows.append({"Model": name,
                 "MAE": mean_absolute_error(y_test, p),
                 "RMSE": np.sqrt(mean_squared_error(y_test, p)),
                 "R2": r2_score(y_test, p)})
results = pd.DataFrame(rows)
results["Train R2"] = [r2_score(y_train, lr.predict(X_train_s)), r2_score(y_train, rf.predict(X_train))]
results.to_csv("results/model_comparison.csv", index=False)
print("\n", results.round(4).to_string(index=False))
best = results.sort_values("RMSE").iloc[0]["Model"]
print("Best model by RMSE:", best)


fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
for ax, (name, p) in zip(axes, pred.items()):
    ax.scatter(y_test, p, alpha=0.4)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_title(f"Actual vs Predicted - {name}")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
save("06_actual_vs_predicted.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
for ax, (name, p) in zip(axes, pred.items()):
    sns.histplot(y_test - p, bins=30, kde=True, ax=ax)
    ax.set_title(f"Residuals - {name}")
    ax.set_xlabel("Actual - Predicted")
save("07_residuals_distribution.png")

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
    ax.bar(results["Model"], results[metric], color=["#4C72B0", "#55A868"])
    ax.set_title(metric)
    ax.set_ylabel(metric)
save("08_model_comparison.png")

importance = pd.Series(rf.feature_importances_, index=features).sort_values()
plt.figure(figsize=(9, 5))
plt.barh(importance.index, importance.values, color="#55A868")
plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance")
save("09_feature_importance.png")


if input("\nPredict a new house? (y/n): ").strip().lower() == "y":
    values = [float(input(f"{f}: ")) for f in features]
    new = pd.DataFrame([values], columns=features)
    price = rf.predict(new)[0] if best == "Random Forest" else lr.predict(scaler.transform(new))[0]
    print(f"Predicted price ({best}): {price:,.0f}")