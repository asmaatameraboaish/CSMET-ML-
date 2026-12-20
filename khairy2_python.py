"""
مشروع: التنبؤ بأسعار العقارات (House Price Prediction)
نسخة بدون أي مكتبات خارجية: Python العادي فقط.

اللي بيعمله الكود:
1. يحمّل بيانات California Housing (ملف housing.csv) تلقائيًا
2. يستكشف البيانات ويحسب الارتباط مع السعر
3. يقسّم البيانات 80% تدريب / 20% اختبار
4. Linear Regression (مكتوب من الصفر بالمعادلة الطبيعية)
5. Random Forest (مكتوب من الصفر)
6. التقييم بـ MAE و RMSE و R2
7. أهمية الخصائص (Feature Importance)
8. تقرير report.html فيه الرسومات (بيتفتح تلقائيًا في المتصفح)
9. حفظ الموديل وتجربة التنبؤ بعقار جديد

التشغيل (من غير pip install):
    python house_price_pure_python.py
"""

import csv
import html
import math
import os
import pickle
import random
import urllib.request
import webbrowser
from bisect import bisect_left

RANDOM_SEED = 42
DATA_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/"
    "master/datasets/housing/housing.csv"
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "housing.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

N_TREES = 30
MAX_DEPTH = 12
MIN_LEAF = 5
MAX_FEATURES = 6  
N_BINS = 32

OCEAN = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
] + ["ocean_" + c for c in OCEAN]


def to_float(text):
    text = text.strip()
    return float(text) if text else None  


def load_data():
    if not os.path.exists(CSV_PATH):
        print("Downloading dataset (one time only)...")
        try:
            urllib.request.urlretrieve(DATA_URL, CSV_PATH)
        except Exception as error:
            if os.path.exists(CSV_PATH):
                os.remove(CSV_PATH)
            print("\nCould not download the data:", error)
            print("Open this link in your browser:\n", DATA_URL)
            print("Save the file as 'housing.csv' next to this script, then run again.")
            raise SystemExit(1)

    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "longitude": to_float(r["longitude"]),
                "latitude": to_float(r["latitude"]),
                "housing_median_age": to_float(r["housing_median_age"]),
                "total_rooms": to_float(r["total_rooms"]),
                "total_bedrooms": to_float(r["total_bedrooms"]),
                "population": to_float(r["population"]),
                "households": to_float(r["households"]),
                "median_income": to_float(r["median_income"]),
                "ocean_proximity": r["ocean_proximity"].strip(),
                "price": to_float(r["median_house_value"]),
            })
    return rows


def make_features(r, bedrooms_median):
    """تحويل صف واحد إلى قائمة أرقام (الخصائص)."""
    beds = r["total_bedrooms"] if r["total_bedrooms"] is not None else bedrooms_median
    rooms = max(r["total_rooms"], 1.0)
    households = max(r["households"], 1.0)
    feats = [
        r["longitude"], r["latitude"], r["housing_median_age"], rooms,
        beds, r["population"], households, r["median_income"],
        rooms / households,
        beds / rooms,
        r["population"] / households,
    ]
    feats += [1.0 if r["ocean_proximity"] == c else 0.0 for c in OCEAN]
    return feats


def mae(y, p):
    return sum(abs(a - b) for a, b in zip(y, p)) / len(y)


def rmse(y, p):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def r2(y, p):
    mean_y = sum(y) / len(y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, p))
    ss_tot = sum((a - mean_y) ** 2 for a in y)
    return 1 - ss_res / ss_tot


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va and vb else 0.0


def solve(A, b):
    """حل المعادلات A*w = b بطريقة Gauss-Jordan."""
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        pivot = M[c][c]
        M[c] = [v / pivot for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * v for a, v in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def fit_linear(X, y):
    cols = list(zip(*X))
    n = len(X)
    means = [sum(c) / n for c in cols]
    stds = [math.sqrt(sum((v - mu) ** 2 for v in c) / n) or 1.0
            for c, mu in zip(cols, means)]

    size = len(X[0]) + 1  # +1 للـ intercept
    A = [[0.0] * size for _ in range(size)]
    b = [0.0] * size
    for row, target in zip(X, y):
        z = [1.0] + [(v - mu) / sd for v, mu, sd in zip(row, means, stds)]
        for i in range(size):
            zi = z[i]
            b[i] += zi * target
            Ai = A[i]
            for j in range(i, size):
                Ai[j] += zi * z[j]
    for i in range(size):
        for j in range(i):
            A[i][j] = A[j][i]
        if i > 0:
            A[i][i] += 1.0  

    return {"means": means, "stds": stds, "w": solve(A, b)}


def predict_linear(model, X):
    w, means, stds = model["w"], model["means"], model["stds"]
    out = []
    for row in X:
        s = w[0]
        for wi, v, mu, sd in zip(w[1:], row, means, stds):
            s += wi * (v - mu) / sd
        out.append(s)
    return out


def make_bins(X):
    edges = []
    for col in zip(*X):
        s = sorted(col)
        n = len(s)
        cand = {s[0]}
        for k in range(1, N_BINS):
            cand.add(s[min(n - 1, k * n // N_BINS)])
        edges.append(sorted(cand))
    return edges


def bin_columns(X, edges):
    """يرجّع البيانات column-major بعد تحويل القيم لأرقام Bins."""
    return [[bisect_left(e, v) for v in col] for col, e in zip(zip(*X), edges)]


def build_tree(Xb, y, idx, depth, rng, imp, n_bins):
    n = len(idx)
    total = 0.0
    for i in idx:
        total += y[i]
    if depth >= MAX_DEPTH or n < 2 * MIN_LEAF:
        return total / n

    base = total * total / n
    best_gain, best_f, best_b = 1e-9, None, None

    for f in rng.sample(range(len(Xb)), MAX_FEATURES):
        col = Xb[f]
        cnt = [0] * n_bins
        sm = [0.0] * n_bins
        for i in idx:
            b = col[i]
            cnt[b] += 1
            sm[b] += y[i]
        cl, sl = 0, 0.0
        for b in range(n_bins - 1):
            c = cnt[b]
            if c == 0:
                continue
            cl += c
            sl += sm[b]
            cr = n - cl
            if cl < MIN_LEAF:
                continue
            if cr < MIN_LEAF:
                break
            sr = total - sl
            gain = sl * sl / cl + sr * sr / cr - base
            if gain > best_gain:
                best_gain, best_f, best_b = gain, f, b

    if best_f is None:
        return total / n

    imp[best_f] += best_gain
    col = Xb[best_f]
    left = [i for i in idx if col[i] <= best_b]
    right = [i for i in idx if col[i] > best_b]
    return (
        best_f,
        best_b,
        build_tree(Xb, y, left, depth + 1, rng, imp, n_bins),
        build_tree(Xb, y, right, depth + 1, rng, imp, n_bins),
    )


def fit_forest(Xb, y, n_bins):
    rng = random.Random(RANDOM_SEED)
    n = len(y)
    imp = [0.0] * len(Xb)
    trees = []
    for t in range(N_TREES):
        sample = [rng.randrange(n) for _ in range(n)]  # Bootstrap
        trees.append(build_tree(Xb, y, sample, 0, rng, imp, n_bins))
        print(f"  tree {t + 1}/{N_TREES} done", end="\r", flush=True)
    print()
    total = sum(imp) or 1.0
    return trees, [v / total for v in imp]


def predict_tree(tree, Xb, i):
    while isinstance(tree, tuple):
        f, b, left, right = tree
        tree = left if Xb[f][i] <= b else right
    return tree


def predict_forest(trees, Xb, n_rows):
    return [sum(predict_tree(t, Xb, i) for t in trees) / len(trees)
            for i in range(n_rows)]


def svg_scatter(actual, pred, title, size=420, pad=45, max_price=520000):
    scale = (size - 2 * pad) / max_price

    def px(v):
        return pad + v * scale

    def py(v):
        return size - pad - v * scale

    parts = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
             f'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="11">',
             f'<text x="{size / 2}" y="20" text-anchor="middle" font-size="14" '
             f'font-weight="bold">{html.escape(title)}</text>']
    for t in range(0, 500001, 100000):
        parts.append(f'<line x1="{px(t)}" y1="{py(0)}" x2="{px(t)}" y2="{py(max_price)}" stroke="#eee"/>')
        parts.append(f'<line x1="{px(0)}" y1="{py(t)}" x2="{px(max_price)}" y2="{py(t)}" stroke="#eee"/>')
        parts.append(f'<text x="{px(t)}" y="{size - pad + 15}" text-anchor="middle">{t // 1000}k</text>')
        parts.append(f'<text x="{pad - 6}" y="{py(t) + 4}" text-anchor="end">{t // 1000}k</text>')
    parts.append(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(max_price)}" y2="{py(max_price)}" '
                 f'stroke="red" stroke-dasharray="5,4"/>')
    for a, p in zip(actual, pred):
        p = min(max(p, 0), max_price)
        parts.append(f'<circle cx="{px(a):.1f}" cy="{py(p):.1f}" r="2" fill="#1f77b4" fill-opacity="0.35"/>')
    parts.append(f'<text x="{size / 2}" y="{size - 8}" text-anchor="middle">Actual price ($)</text>')
    parts.append(f'<text x="12" y="{size / 2}" text-anchor="middle" '
                 f'transform="rotate(-90 12 {size / 2})">Predicted price ($)</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_bars(names, values, title, width=520, row_h=26, left=190):
    height = 40 + row_h * len(names)
    top = max(values) or 1.0
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             f'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12">',
             f'<text x="{width / 2}" y="20" text-anchor="middle" font-size="14" '
             f'font-weight="bold">{html.escape(title)}</text>']
    for k, (name, v) in enumerate(zip(names, values)):
        y = 36 + k * row_h
        w = (width - left - 60) * v / top
        parts.append(f'<text x="{left - 8}" y="{y + 15}" text-anchor="end">{html.escape(name)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="18" fill="teal"/>')
        parts.append(f'<text x="{left + w + 5}" y="{y + 14}">{v * 100:.1f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_report(results, y_test, pred_lin, pred_rf, imp_names, imp_values):
    rng = random.Random(RANDOM_SEED)
    pick = rng.sample(range(len(y_test)), min(1200, len(y_test)))
    act = [y_test[i] for i in pick]

    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>${m['mae']:,.0f}</td>"
        f"<td>${m['rmse']:,.0f}</td><td>{m['r2']:.3f}</td></tr>"
        for name, m in results.items()
    )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>House Price Prediction Report</title>
<style>
body {{ font-family: sans-serif; margin: 30px; color: #222; }}
table {{ border-collapse: collapse; margin-bottom: 25px; }}
td, th {{ border: 1px solid #ccc; padding: 8px 16px; text-align: center; }}
th {{ background: #f0f0f0; }}
.row {{ display: flex; flex-wrap: wrap; gap: 20px; }}
</style></head><body>
<h1>House Price Prediction Report</h1>
<table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R2</th></tr>{rows}</table>
<div class="row">
{svg_scatter(act, [pred_lin[i] for i in pick], "Linear Regression")}
{svg_scatter(act, [pred_rf[i] for i in pick], "Random Forest")}
</div>
{svg_bars(imp_names, imp_values, "Feature Importance (Random Forest)")}
</body></html>"""
    path = os.path.join(OUT_DIR, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path



def main():
    random.seed(RANDOM_SEED)

    
    rows = load_data()
    print("=" * 60)
    print("1) Data overview")
    print("=" * 60)
    prices = [r["price"] for r in rows]
    missing = sum(1 for r in rows if r["total_bedrooms"] is None)
    print(f"Rows: {len(rows)}")
    print(f"Missing total_bedrooms: {missing} (filled with the median)")
    print(f"Price: min ${min(prices):,.0f} | mean ${sum(prices) / len(prices):,.0f} "
          f"| max ${max(prices):,.0f}")

    
    random.shuffle(rows)
    cut = int(len(rows) * 0.8)
    train_rows, test_rows = rows[:cut], rows[cut:]
    beds = sorted(r["total_bedrooms"] for r in train_rows if r["total_bedrooms"] is not None)
    bedrooms_median = beds[len(beds) // 2]

    X_train = [make_features(r, bedrooms_median) for r in train_rows]
    X_test = [make_features(r, bedrooms_median) for r in test_rows]
    y_train = [r["price"] for r in train_rows]
    y_test = [r["price"] for r in test_rows]
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    print("\nCorrelation with price:")
    corr = sorted(
        ((name, pearson([row[k] for row in X_train], y_train))
         for k, name in enumerate(FEATURES)),
        key=lambda t: -abs(t[1]))
    for name, c in corr[:8]:
        print(f"  {name:26s} {c:+.3f}  {'#' * int(abs(c) * 30)}")

    
    print("\n" + "=" * 60)
    print("2) Training models")
    print("=" * 60)
    print("Training Linear Regression...")
    lin = fit_linear(X_train, y_train)
    pred_lin = predict_linear(lin, X_test)

    
    print(f"Training Random Forest ({N_TREES} trees)...")
    edges = make_bins(X_train)
    n_bins = max(len(e) for e in edges) + 1
    Xb_train = bin_columns(X_train, edges)
    Xb_test = bin_columns(X_test, edges)
    trees, importance = fit_forest(Xb_train, y_train, n_bins)
    pred_rf = predict_forest(trees, Xb_test, len(X_test))

    
    results = {
        "Linear Regression": {"mae": mae(y_test, pred_lin), "rmse": rmse(y_test, pred_lin),
                              "r2": r2(y_test, pred_lin)},
        "Random Forest": {"mae": mae(y_test, pred_rf), "rmse": rmse(y_test, pred_rf),
                          "r2": r2(y_test, pred_rf)},
    }
    print("\n" + "=" * 60)
    print("3) Results on the test set")
    print("=" * 60)
    print(f"{'Model':20s}{'MAE':>12s}{'RMSE':>12s}{'R2':>8s}")
    for name, m in results.items():
        print(f"{name:20s}{'$' + format(m['mae'], ',.0f'):>12s}"
              f"{'$' + format(m['rmse'], ',.0f'):>12s}{m['r2']:>8.3f}")
    best_name = min(results, key=lambda k: results[k]["rmse"])
    print(f"\nBest model: {best_name}")

    
    order = sorted(range(len(FEATURES)), key=lambda k: -importance[k])[:10]
    imp_names = [FEATURES[k] for k in order]
    imp_values = [importance[k] for k in order]
    print("\nFeature importance (Random Forest):")
    for name, v in zip(imp_names, imp_values):
        print(f"  {name:26s} {v * 100:5.1f}%  {'#' * int(v * 60)}")

    print("\nSample predictions (Random Forest):")
    print(f"  {'Actual':>10s} {'Predicted':>12s}")
    for i in range(8):
        print(f"  {'$' + format(y_test[i], ',.0f'):>10s} {'$' + format(pred_rf[i], ',.0f'):>12s}")

    
    report = write_report(results, y_test, pred_lin, pred_rf, imp_names, imp_values)
    with open(os.path.join(OUT_DIR, "model_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "MAE", "RMSE", "R2"])
        for name, m in results.items():
            w.writerow([name, round(m["mae"], 2), round(m["rmse"], 2), round(m["r2"], 4)])

    model_path = os.path.join(OUT_DIR, "house_price_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"linear": lin, "forest": trees, "edges": edges,
                     "features": FEATURES, "bedrooms_median": bedrooms_median}, f)

    
    new_house = {
        "longitude": -118.25, "latitude": 34.05, "housing_median_age": 20.0,
        "total_rooms": 2500.0, "total_bedrooms": 500.0, "population": 1200.0,
        "households": 450.0, "median_income": 5.0, "ocean_proximity": "<1H OCEAN",
    }
    feats = make_features(new_house, bedrooms_median)
    p_lin = predict_linear(lin, [feats])[0]
    p_rf = predict_forest(trees, bin_columns([feats], edges), 1)[0]
    print("\n" + "=" * 60)
    print("4) Predicting a new house")
    print("=" * 60)
    print(f"Linear Regression: ${p_lin:,.0f}")
    print(f"Random Forest:     ${p_rf:,.0f}")

    print(f"\nDone! Files saved in: {OUT_DIR}")
    print("Opening report.html in your browser...")
    try:
        webbrowser.open("file:///" + report.replace("\\", "/"))
    except Exception:
        print("Open this file manually:", report)


if __name__ == "__main__":
    main()
