# Fake Review Detection (starter project)

## What it does
- Uses review text plus basic metadata features.
- Trains a TF-IDF + Logistic Regression baseline.
- Prints Accuracy, Precision, Recall, F1-score and saves a confusion matrix.
- Provides a small Flask web page to test a review.

## Important dataset note
`data/reviews.csv` is a **synthetic demo dataset** created only to test that the code runs. Its evaluation scores are not meaningful evidence of real-world performance. Replace it with a labeled, legally usable dataset before drawing conclusions.

## Setup (Windows PowerShell)
Run these commands from this folder:

```powershell
python -m venv ml_env
.\ml_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train_model.py
python app.py
```

Open http://127.0.0.1:5000 in your browser.

If PowerShell blocks activation, you can run the environment's Python directly:
```powershell
.\ml_env\Scripts\python.exe -m pip install -r requirements.txt
.\ml_env\Scripts\python.exe src\train_model.py
.\ml_env\Scripts\python.exe app.py
```

## Dataset columns
- `review_text`: review body
- `label`: 0 = real, 1 = fake
- `rating`: rating from 1 to 5
- `user_review_count`: number of reviews by user
- `account_age_days`: account age in days
- `product_review_count`: number of reviews for the product
- `review_hour`: hour of day review was posted (0–23)

## Suggested next steps
1. Replace synthetic rows with a real labeled dataset.
2. Add proper timestamp-derived features and user behavior features where available.
3. Compare Logistic Regression with other models.
4. Evaluate using a realistic split and avoid data leakage.
5. Document limitations and fairness/privacy considerations.


## Input Text:
The product works well, but delivery was slow.
BEST PRODUCT EVER!!! PERFECT!!! BUY NOW!!!