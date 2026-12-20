import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)


# ---------- Data ----------
# To use a real dataset: df = pd.read_csv("houses.csv") and adjust the column names
def make_fake_data(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "area": rng.integers(60, 400, n),
        "rooms": rng.integers(1, 7, n),
        "bathrooms": rng.integers(1, 4, n),
        "age": rng.integers(0, 40, n),
        "location": rng.choice(["Cairo", "Giza", "Alexandria", "Tanta"], n),
    })
    loc_price = df["location"].map({"Cairo": 25000, "Giza": 20000,
                                    "Alexandria": 18000, "Tanta": 10000})
    df["price"] = (df["area"] * loc_price + df["rooms"] * 80000
                   + df["bathrooms"] * 50000 - df["age"] * 20000
                   + rng.normal(0, 200000, n))
    return df


# ---------- Training (once, at startup) ----------
print("Training models...")
df = make_fake_data()
X = df.drop(columns=["price"])
y = df["price"]
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()


def build_prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
}
fitted, results = {}, []
for name, model in models.items():
    pipe = Pipeline([("prep", build_prep()), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results.append({
        "name": name,
        "mae": round(mean_absolute_error(y_test, pred)),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred)))),
        "r2": round(r2_score(y_test, pred), 4),
    })
    fitted[name] = pipe

rf = fitted["Random Forest"]
feat_names = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_,
                index=feat_names).sort_values(ascending=False)
importance = [{"name": n.split("__")[-1], "value": round(float(v) * 100, 1)}
              for n, v in imp.items()]
print("Training complete.")

# ---------- Page ----------
PAGE = """
<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Prediction</title>
<style>
  body { font-family: Arial, Helvetica, sans-serif; background:#0f172a; color:#e2e8f0;
         margin:0; padding:24px; }
  .wrap { max-width: 900px; margin:auto; }
  h1 { text-align:center; margin-bottom:4px; }
  .sub { text-align:center; color:#94a3b8; margin-bottom:24px; }
  .card { background:#1e293b; border-radius:12px; padding:20px; margin-bottom:20px; }
  label { display:block; margin:12px 0 4px; color:#cbd5e1; }
  input, select { width:100%; padding:10px; border-radius:8px; border:1px solid #334155;
                  background:#0f172a; color:#e2e8f0; font-size:16px; box-sizing:border-box; }
  button { margin-top:18px; width:100%; padding:12px; font-size:18px; border:0;
           border-radius:8px; background:#22c55e; color:#052e16; cursor:pointer; font-weight:bold; }
  button:hover { background:#16a34a; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .price { font-size:28px; color:#4ade80; font-weight:bold; text-align:center; margin:6px 0; }
  .small { text-align:center; color:#94a3b8; }
  table { width:100%; border-collapse:collapse; }
  th, td { padding:10px; border-bottom:1px solid #334155; text-align:center; }
  th { color:#94a3b8; }
  .bar-row { display:flex; align-items:center; margin:8px 0; gap:10px; }
  .bar-name { width:150px; font-size:14px; text-align:right; }
  .bar-bg { flex:1; background:#0f172a; border-radius:6px; height:20px; }
  .bar { background:#38bdf8; height:20px; border-radius:6px; }
  .bar-val { width:55px; font-size:14px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🏠 House Price Prediction</h1>
  <div class="sub">Estimate a property's approximate price from its features</div>

  <div class="card">
    <h3>Property Features</h3>
    <div class="grid">
      <div><label>Area (m²)</label><input id="area" type="number" value="150" min="30" max="1000"></div>
      <div><label>Rooms</label><input id="rooms" type="number" value="3" min="1" max="10"></div>
      <div><label>Bathrooms</label><input id="bathrooms" type="number" value="2" min="1" max="6"></div>
      <div><label>Property Age (years)</label><input id="age" type="number" value="5" min="0" max="80"></div>
    </div>
    <label>Location</label>
    <select id="location">
      <option>Cairo</option><option>Giza</option><option>Alexandria</option>
      <option selected>Tanta</option>
    </select>
    <button onclick="predict()">Predict Price</button>
    <div id="out" style="margin-top:20px"></div>
  </div>

  <div class="card">
    <h3>Model Evaluation</h3>
    <table>
      <tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>
      {% for r in results %}
      <tr><td>{{ r.name }}</td><td>{{ "{:,}".format(r.mae) }}</td>
          <td>{{ "{:,}".format(r.rmse) }}</td><td>{{ r.r2 }}</td></tr>
      {% endfor %}
    </table>
    <p class="small">MAE and RMSE are in EGP (lower is better). R² closer to 1 is better.</p>
  </div>

  <div class="card">
    <h3>Feature Importance (Random Forest)</h3>
    {% for f in importance %}
    <div class="bar-row">
      <div class="bar-name">{{ f.name }}</div>
      <div class="bar-bg"><div class="bar" style="width: {{ f.value }}%"></div></div>
      <div class="bar-val">{{ f.value }}%</div>
    </div>
    {% endfor %}
  </div>
</div>

<script>
async function predict() {
  const body = {
    area: +document.getElementById('area').value,
    rooms: +document.getElementById('rooms').value,
    bathrooms: +document.getElementById('bathrooms').value,
    age: +document.getElementById('age').value,
    location: document.getElementById('location').value
  };
  const res = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const data = await res.json();
  let html = '';
  for (const [name, price] of Object.entries(data)) {
    html += '<div class="small">' + name + '</div>' +
            '<div class="price">' + Math.round(price).toLocaleString() + ' EGP</div>';
  }
  document.getElementById('out').innerHTML = html;
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, results=results, importance=importance)


@app.route("/predict", methods=["POST"])
def predict():
    d = request.get_json()
    house = pd.DataFrame([{
        "area": d["area"], "rooms": d["rooms"], "bathrooms": d["bathrooms"],
        "age": d["age"], "location": d["location"],
    }])
    return jsonify({name: float(p.predict(house)[0]) for name, p in fitted.items()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
