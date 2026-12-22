# 🧊 Fridge Rescue

**Machine-learning model that flags which groceries are most likely to go to waste, so you use them first.**

Fridge Rescue takes a purchased item (what it is, how much, how much it cost, how long it lasts) and predicts a **waste-risk level** of *Low*, *Medium* or *High*. It then turns that into a plain-language action: use it first, use it soon, or no rush.

<p align="center">
  <img src="assets/01_risk_distribution.png" width="48%" alt="Waste risk class distribution">
  <img src="assets/02_risk_by_category.png" width="48%" alt="Waste risk by product category">
</p>

## How it works

```mermaid
flowchart LR
    A[Grocery transactions<br/>1.6M rows] --> B[Clean + de-duplicate]
    B --> C[Select 5 features<br/>quantity, spend, shelf life,<br/>product, category]
    C --> D[Split by household<br/>80 / 20]
    D --> E[Preprocess<br/>impute, scale, one-hot]
    E --> F[Dummy vs Logistic Regression<br/>vs Random Forest]
    F --> G[Best model<br/>saved as .pkl]
    G --> H[Waste risk +<br/>use-first recommendation]
```

| Risk | Recommendation shown to the user |
|---|---|
| High | **Use First - High Priority** |
| Medium | **Use Soon - Medium Priority** |
| Low | Normal Priority |

## The data

1,615,904 grocery purchase records across 10 product categories, with engineered behaviour features (purchase frequency, purchase intervals, consumption ratio and so on). The target is heavily imbalanced:

| Waste risk | Records | Share |
|---|---:|---:|
| Low | 1,399,693 | 86.6% |
| Medium | 186,577 | 11.5% |
| High | 29,634 | 1.8% |

Schema and a small sample are in [`data/`](data/). The full CSV is not tracked in git because of its size.

## Method

- **Features:** `QUANTITY`, `SALES_VALUE`, `estimated_shelf_life`, `COMMODITY_DESC`, `final_category`
- **Split by household** (`GroupShuffleSplit`, 80/20): no customer appears in both train and test, which avoids leaking one household's habits into the test set. A 200,000-row random sample is used for experiments.
- **Preprocessing:** median imputation + standard scaling for numbers; most-frequent imputation + one-hot encoding for categories.
- **Class imbalance:** handled with `class_weight` ("balanced" / "balanced_subsample") and judged on **macro** F1 rather than accuracy.
- **Models:** majority-class baseline, Logistic Regression, Random Forest (150 trees, depth 18).

## Results

Test set: 38,808 records from households unseen in training.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Dummy (most frequent) | 0.864 | 0.288 | 0.333 | 0.309 |
| Logistic Regression | 0.999 | 0.988 | 1.000 | 0.994 |
| **Random Forest** | **1.000** | **1.000** | **1.000** | **1.000** |

<p align="center">
  <img src="assets/04_model_comparison.png" width="48%" alt="Model comparison">
  <img src="assets/03_confusion_matrix.png" width="48%" alt="Confusion matrix">
</p>
<p align="center">
  <img src="assets/05_feature_importance.png" width="70%" alt="Random Forest feature importance">
</p>

### ⚠️ Reading these scores honestly

The near-perfect scores should not be read as "the model predicts real-world food waste at 100%". The `waste_risk` labels in this dataset are **rule-generated**, not observed waste: a depth-4 decision tree using only `QUANTITY` and `estimated_shelf_life` also reproduces the labels exactly, and `estimated_shelf_life` takes a single fixed value per category. So the models are learning the labelling rule (buying a lot of a short-life item means high risk), which is why quantity dominates the feature importance.

That makes this a clean proof of concept for the pipeline and the recommendation logic. Predicting *actual* waste would need ground-truth signals such as logged throw-aways, fridge inventory or consumption data.

## Quick start

```bash
git clone https://github.com/asem-gg/fridge-rescue.git
cd fridge-rescue
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Score some groceries** with the saved model:

```bash
python src/predict.py
```

```
 QUANTITY  SALES_VALUE  estimated_shelf_life COMMODITY_DESC final_category Predicted Risk             Recommendation
        5         5.15                     6           milk          dairy           High  Use First - High Priority
        2         3.50                     7     fresh food      vegetable         Medium Use Soon - Medium Priority
        1         2.00                    30    soft drinks       beverage            Low            Normal Priority
```

**Retrain** (place the full CSV in `data/` first, see [`data/README.md`](data/README.md)):

```bash
python src/train.py --data data/final_food_waste_dataset_v2.csv
```

> The saved model was trained with scikit-learn 1.6.1, which is why `requirements.txt` pins it. Loading a `.pkl` with a different version can fail.

## Graphical interface

A small web app (Streamlit) sits on top of the saved model so you can use it without touching code.

<p align="center">
  <img src="assets/gui_check_a_product.png" width="48%" alt="Check a product tab">
  <img src="assets/gui_basket.png" width="48%" alt="My fridge basket tab">
</p>

- **Check a product:** pick a product, quantity and price, and get the risk level, the advice and the model's confidence.
- **My fridge basket:** add several items (or load an example) and get a ranked "what to use first" list you can download as CSV.
- **About the model:** metrics, charts and the note about the rule-based labels.

Run it:

```bash
# Windows: double-click run_app.bat   (Mac/Linux: ./run_app.sh)
# or manually, after installing the requirements:
streamlit run src/app.py
```

It opens at http://localhost:8501.

## Repository layout

```
fridge-rescue/
├── assets/          charts and app screenshots used in this README
├── data/            dataset schema + 2,100-row sample
├── models/          fridge_rescue_model.pkl, product_catalog.json
├── notebooks/       Final_ML_Project.ipynb (full exploration, with outputs)
├── results/         model_comparison.csv
├── src/             app.py (GUI), train.py, predict.py, build_catalog.py
├── .streamlit/      app theme
├── run_app.bat      one-click launcher (Windows)
├── run_app.sh       launcher (Mac/Linux)
└── requirements.txt
```

## Ideas for next steps

- Replace rule-derived labels with real waste or consumption data
- Per-item shelf life that varies by product, not only by category
- A small app (Streamlit or mobile) where you scan a receipt and get a "use first" list
- Add expiry-date reminders
