# 🩺 Breast Cancer Prediction App

End-to-end ML app: Logistic Regression (with StandardScaler in one Pipeline) on the
Breast Cancer Wisconsin dataset, served with Streamlit.

**Live demo:** _(paste your Streamlit link here)_

## Features
- Predict for a single patient (manual input or load a sample)
- Batch prediction from a CSV file
- Model info: accuracy, confusion matrix, top features

## Run locally
```bash
pip install -r requirements.txt
python train.py          # optional: retrains and saves model.joblib
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `model_utils.py` | Training and loading logic |
| `train.py` | Retrain the model |
| `breast_cancer.csv` | Dataset |
| `model.joblib` | Saved model (auto-retrains if incompatible) |
| `notebook.ipynb` | Original exploration notebook |

> Educational project only, not for medical use.
