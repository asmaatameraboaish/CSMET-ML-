# Scam / Ham Email Classifier

Sorts an email into **scam** or **ham** (legitimate). TF-IDF over word and character n-grams feeds a calibrated Linear SVM, and a Streamlit app wraps it.

## Results

Held-out test split: 20% of the data (6,877 emails), never seen during training.

| Metric | Score |
| --- | --- |
| Accuracy | 99.39% |
| Precision (scam) | 99.35% |
| Recall (scam) | 99.35% |
| F1 (scam) | 99.35% |
| ROC-AUC | 0.9997 |

Confusion matrix: 21 ham flagged as scam, 21 scams missed. Numbers come from `python train.py`, which prints them and writes them into the model file.

## Dataset

`data/emails.csv` holds 34,383 real emails: 18,244 ham, 16,139 scam. Duplicates removed.

- Enron-Spam (AUEB preprocessed version), 29,884 emails
- Apache SpamAssassin public corpus, 4,499 emails

## Run it

```bash
pip install -r requirements.txt
python train.py          # ~1 min, rewrites model/model.joblib
streamlit run app.py     # opens http://localhost:8501
```

The trained model ships in `model/model.joblib`, so the app runs straight after `pip install`.

## Use the model in code

```python
import joblib
from preprocess import email_to_text

model = joblib.load("model/model.joblib")["pipeline"]
score = model.predict_proba([email_to_text(subject, body)])[0][1]  # 1.0 = scam
```

## Layout

```
app.py            Streamlit UI: single email + batch CSV
train.py          training and evaluation
preprocess.py     HTML stripping, cleanup, 4000-char cut
data/emails.csv   dataset
model/model.joblib trained pipeline (vectorizers + calibrated SVM)
```

## Note

The data is English and dates from 1999-2005, so very new scam styles (crypto, delivery-SMS phishing) may score lower. Retraining on fresher mail is a one-file change: point `DATA_PATH` at a CSV with `label` (0/1) and `text` columns.
