import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("houses.csv")
X = data[["median_income", "house_age", "rooms"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MAE:", round(mean_absolute_error(y_test, pred)))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5))
print("R2:", round(r2_score(y_test, pred), 3))
print("coefficients:", model.coef_.round(1).tolist())
print("intercept:", round(model.intercept_, 1))

new = pd.DataFrame([[4, 20, 2000]], columns=X.columns)
print("new house price:", model.predict(new).round(1))
