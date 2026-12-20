"""Fridge Rescue - graphical interface (Streamlit).

Run from the project root:
    streamlit run src/app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "fridge_rescue_model.pkl"
CATALOG_PATH = ROOT / "models" / "product_catalog.json"
RESULTS_PATH = ROOT / "results" / "model_comparison.csv"
ASSETS = ROOT / "assets"

RISK_STYLE = {
    "High": {"color": "#c0392b", "bg": "#fbe9e6", "advice": "Use First - High Priority", "icon": "🔴"},
    "Medium": {"color": "#c77d0a", "bg": "#fdf2de", "advice": "Use Soon - Medium Priority", "icon": "🟠"},
    "Low": {"color": "#1f7a5c", "bg": "#e6f3ee", "advice": "Normal Priority", "icon": "🟢"},
}
ORDER = {"High": 0, "Medium": 1, "Low": 2}

st.set_page_config(page_title="Fridge Rescue", page_icon="🧊", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 4rem; max-width: 1100px;}
      .hero {background: linear-gradient(135deg,#e6f3ee 0%,#ffffff 70%); border:1px solid #d5e2de;
             border-radius:16px; padding:1.2rem 1.6rem; margin-bottom:1rem;}
      .hero h1 {margin:0; color:#1f7a5c; font-size:2.1rem;}
      .hero p {margin:.2rem 0 0; color:#4b5f5a;}
      .result {border-radius:14px; padding:1.1rem 1.4rem; border-left:8px solid; margin-top:.5rem;}
      .result .label {font-size:.9rem; opacity:.8;}
      .result .risk {font-size:2rem; font-weight:800; line-height:1.2;}
      .result .advice {font-size:1.15rem; font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def predict(items: list[dict]) -> pd.DataFrame:
    """Return the items with predicted risk, advice and class probabilities."""
    model = load_model()
    df = pd.DataFrame(items)
    features = df[["QUANTITY", "SALES_VALUE", "estimated_shelf_life", "COMMODITY_DESC", "final_category"]]
    df["Risk"] = model.predict(features)
    proba = pd.DataFrame(model.predict_proba(features), columns=model.classes_)
    for cls in ("High", "Medium", "Low"):
        df[f"P({cls})"] = proba[cls].values if cls in proba else 0.0
    df["Advice"] = df["Risk"].map(lambda r: RISK_STYLE[r]["advice"])
    return df


def make_item(product: str, quantity: float, price: float, shelf_life: int, catalog: dict) -> dict:
    return {
        "COMMODITY_DESC": product,
        "final_category": catalog[product]["category"],
        "QUANTITY": float(quantity),
        "SALES_VALUE": float(price),
        "estimated_shelf_life": int(shelf_life),
    }


def result_card(risk: str, advice: str) -> str:
    s = RISK_STYLE[risk]
    return (
        f'<div class="result" style="background:{s["bg"]};border-color:{s["color"]};color:{s["color"]}">'
        f'<div class="label">Predicted waste risk</div>'
        f'<div class="risk">{s["icon"]} {risk}</div>'
        f'<div class="advice">{advice}</div></div>'
    )


def explain(item: dict, risk: str) -> str:
    q, d = item["QUANTITY"], item["estimated_shelf_life"]
    q = int(q) if float(q).is_integer() else q
    if risk == "High":
        return f"Buying {q} units of something that lasts about {d} days is more than most households finish in time. Eat this first."
    if risk == "Medium":
        return f"{q} units with about {d} days of shelf life is borderline. Plan to use it soon."
    return f"{q} unit(s) with about {d} days of shelf life should be used up comfortably."


# ---------------------------------------------------------------- layout
catalog = load_catalog()
products = sorted(catalog)

st.markdown(
    '<div class="hero"><h1>🧊 Fridge Rescue</h1>'
    "<p>Tell us what you bought. We predict what is likely to go to waste and what to eat first.</p></div>",
    unsafe_allow_html=True,
)

tab_check, tab_basket, tab_about = st.tabs(["Check a product", "My fridge basket", "About the model"])

# ------------------------------------------------------------ tab 1: single
with tab_check:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Product details")
        product = st.selectbox("Product", products, index=products.index("fluid milk products") if "fluid milk products" in products else 0, key="single_product")
        info = catalog[product]
        qty = st.number_input("Quantity (units)", min_value=1.0, max_value=100.0, value=5.0, step=1.0, key="single_qty")
        unit_price = info["unit_price"]
        price = st.number_input("Total price paid ($)", min_value=0.0, max_value=1000.0,
                                value=round(unit_price * qty, 2), step=0.5, key=f"single_price_{product}_{qty}")
        shelf = st.number_input("Shelf life (days)", min_value=1, max_value=365, value=int(info["shelf_life"]),
                                key=f"single_shelf_{product}")
        st.caption(f"Category: **{info['category']}** · typical shelf life for this category: {info['shelf_life']} days")
        go = st.button("Predict waste risk", type="primary", width="stretch")

    with right:
        st.subheader("Result")
        if go or "single_last" in st.session_state:
            if go:
                item = make_item(product, qty, price, shelf, catalog)
                res = predict([item]).iloc[0]
                st.session_state["single_last"] = (item, res.to_dict())
            item, res = st.session_state["single_last"]
            st.markdown(result_card(res["Risk"], res["Advice"]), unsafe_allow_html=True)
            st.write("")
            st.write(explain(item, res["Risk"]))
            st.write("**Model confidence**")
            for cls in ("High", "Medium", "Low"):
                p = float(res[f"P({cls})"])
                st.progress(min(max(p, 0.0), 1.0), text=f"{cls}: {p:.0%}")
        else:
            st.info("Fill in the details on the left and press **Predict waste risk**.")

# ------------------------------------------------------------ tab 2: basket
with tab_basket:
    st.subheader("Build your basket")
    st.caption("Add what is in your fridge, then get a ranked list of what to use first.")
    if "basket" not in st.session_state:
        st.session_state["basket"] = []

    with st.form("add_item", clear_on_submit=False):
        c1, c2, c3 = st.columns([2, 1, 1])
        b_product = c1.selectbox("Product", products, key="basket_product")
        b_qty = c2.number_input("Quantity", min_value=1.0, max_value=100.0, value=2.0, step=1.0, key="basket_qty")
        b_price = c3.number_input("Total price ($), 0 = typical", min_value=0.0, max_value=1000.0,
                                  value=0.0, step=0.5, key="basket_price")
        add = st.form_submit_button("Add to basket", width="stretch")
    if add:
        b_info = catalog[b_product]
        price_paid = b_price if b_price > 0 else round(b_info["unit_price"] * b_qty, 2)
        st.session_state["basket"].append(
            make_item(b_product, b_qty, price_paid, b_info["shelf_life"], catalog)
        )

    b1, b2 = st.columns(2)
    if b1.button("Load an example basket", width="stretch"):
        demo = [("fluid milk products", 5, 5.15), ("beef", 3, 14.0), ("tropical fruit", 4, 6.0),
                ("soft drinks", 1, 2.0), ("cold cereal", 1, 4.0), ("yogurt", 6, 5.0), ("bacon", 1, 3.0)]
        st.session_state["basket"] = [make_item(p, q, pr, catalog[p]["shelf_life"], catalog)
                                      for p, q, pr in demo if p in catalog]
    if b2.button("Clear basket", width="stretch"):
        st.session_state["basket"] = []

    st.divider()
    st.subheader("What to use first")
    if st.session_state["basket"]:
        out = predict(st.session_state["basket"])
        out["_o"] = out["Risk"].map(ORDER)
        out = out.sort_values(["_o", "QUANTITY"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
        counts = out["Risk"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("🔴 Use first", int(counts.get("High", 0)))
        m2.metric("🟠 Use soon", int(counts.get("Medium", 0)))
        m3.metric("🟢 No rush", int(counts.get("Low", 0)))

        show = out.rename(columns={
            "COMMODITY_DESC": "Product", "final_category": "Category", "QUANTITY": "Qty",
            "SALES_VALUE": "Price ($)", "estimated_shelf_life": "Shelf life (days)",
        })[["Product", "Category", "Qty", "Price ($)", "Shelf life (days)", "Risk", "Advice"]]
        show.index = show.index + 1

        def color_row(row):
            s = RISK_STYLE[row["Risk"]]
            return [f"background-color:{s['bg']};color:#17302b"] * len(row)

        st.dataframe(show.style.apply(color_row, axis=1).format({"Price ($)": "{:.2f}", "Qty": "{:g}"}), width="stretch")
        st.download_button("Download the list (CSV)", show.to_csv(index_label="Rank").encode("utf-8"),
                           file_name="fridge_rescue_priority_list.csv", mime="text/csv")
    else:
        st.info("Your basket is empty. Add an item above or load the example basket.")

# ------------------------------------------------------------ tab 3: about
with tab_about:
    st.subheader("How it works")
    st.markdown(
        """
1. The model receives five inputs: **quantity, price, shelf life, product and category**.
2. A scikit-learn pipeline fills gaps, scales numbers and one-hot encodes the text columns.
3. A **Random Forest** (150 trees) predicts **Low, Medium or High** waste risk.
4. The risk becomes advice: *Use First*, *Use Soon* or *Normal Priority*.
        """
    )
    if RESULTS_PATH.exists():
        st.subheader("Model comparison (held-out households)")
        res = pd.read_csv(RESULTS_PATH).round(3)
        st.dataframe(res, hide_index=True, width="stretch")
    st.warning(
        "**Read the scores with care.** The risk labels in the dataset are generated from rules "
        "(large quantity combined with a short shelf life), so the near-perfect scores show that the model "
        "learned that rule. It is a proof of concept. Predicting real waste would need data on what people "
        "actually throw away."
    )
    imgs = [("01_risk_distribution.png", "Risk class distribution"), ("02_risk_by_category.png", "Risk by category"),
            ("05_feature_importance.png", "Feature importance"), ("03_confusion_matrix.png", "Confusion matrix")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(imgs):
        if (ASSETS / f).exists():
            cols[i % 2].image(str(ASSETS / f), caption=cap, width="stretch")
