# Sentiment Analysis Using Machine Learning

A university demonstration project that inspects a locally supplied IMDb review dataset, trains and compares Multinomial Naive Bayes and Logistic Regression, and serves real predictions through a Streamlit dashboard.

The project color palette is used across the dashboard and generated charts: `#E4EEEA` (light background), `#A9CDB8` (soft green), `#3E8E7E` (teal accent), and `#123B36` (deep green text and navigation).

## Features

- Adapts to common review and sentiment column names and CSV, Parquet, JSON, or JSONL files.
- Reports missing/invalid rows, duplicate reviews, label balance, and the detected source columns.
- Preserves negations while cleaning HTML, casing, punctuation, links, and whitespace.
- Fits TF-IDF inside each model pipeline to prevent test data leakage.
- Uses one reproducible, stratified 80/20 split for both models.
- Saves both fitted pipelines, metrics, confusion matrices, and classification reports.
- Provides six dashboard pages: overview, prediction, performance, dataset explorer, NLP lessons, and project information.

## Dataset

Place the dataset in the `data/` directory (for example, `data/IMDB Dataset.csv`). The loader checks `data/` first and also supports the supplied `IMDB Dataset.csv` at the project root, so it does not need to be moved. The provided file has 50,000 records with `review` and `sentiment` columns, balanced at 25,000 per label; inspection found 418 duplicate reviews and no blank review/label rows. Training removes those duplicates before splitting. Do not replace the supplied dataset with generated data. Supported sentiment values include positive/negative and 1/0.

The loader automatically finds a supported file and column names, removes blank rows and duplicate reviews, and errors with a clear explanation for unsupported schemas or labels. The source attribution for the common IMDb dataset is IMDb Movie Reviews (Kaggle); this project uses only the local file.

## Setup on Windows

Open PowerShell or the VS Code terminal in the project folder:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for that terminal session, then activate again. The project is also compatible with Command Prompt activation via `venv\Scripts\activate.bat`.

## Train and run

Ensure the dataset is under `data/`, then train once:

```powershell
python -m src.train
```

Training prints the actual measured metrics and saves `models/naive_bayes_model.joblib`, `models/logistic_regression_model.joblib`, and `models/model_metrics.json`. It also writes comparison and confusion matrix PNGs under `artifacts/`. The app does not retrain on startup.

Launch the dashboard:

```powershell
streamlit run app.py
```

To retrain after changing the dataset or pipeline, rerun `python -m src.train`. Use the sidebar to navigate among all six pages. Prediction requires a non-empty review and a trained model artifact.

## Project structure

```text
.
├── app.py                    # Streamlit dashboard and pages
├── requirements.txt
├── README.md
├── data/                     # Put the local dataset here
├── models/                   # Trained model and metrics output
├── artifacts/                # Additional evaluation outputs
├── assets/style.css          # Dashboard theme
└── src/
    ├── data_loader.py        # Discovery, schema adaptation, validation
    ├── preprocessing.py      # HTML/text cleanup, negation retention
    ├── train.py              # Split, fit, evaluate, persist
    ├── predict.py            # Model loading and prediction helper
    └── evaluation.py         # Metrics reader
```

## Technical notes

### Preprocessing and TF-IDF

The text normalizer lowercases text, decodes HTML entities, strips HTML tags and URLs, removes non-word punctuation while preserving apostrophes, and collapses whitespace. Stopword removal and stemming are intentionally omitted: both can erase useful sentiment context, especially negation and word forms. The TF-IDF vectorizer uses up to 50,000 features, unigram and bigram terms, `min_df=2`, `max_df=0.98`, and sublinear term frequency. These settings keep common phrases, filter one-off noise and near-universal terms, and limit vocabulary size.

The vectorizer is the first stage of each scikit-learn `Pipeline`; it is fit only on training text. Logistic Regression uses L2 regularization (`C=4`) and a fixed random seed. Multinomial Naive Bayes uses additive smoothing (`alpha=0.5`).

### Algorithms

- **Multinomial Naive Bayes** estimates class probabilities from word-feature frequencies with a conditional-independence assumption. It is efficient on sparse text vectors.
- **Logistic Regression** learns regularized feature weights and maps the linear score to probabilities. It is a strong, interpretable linear baseline for text classification.

Both return probability estimates. The dashboard selects the best model by measured positive-class F1, not by assumption.

### Evaluation metrics

Accuracy is the fraction of correct predictions. Positive-class precision measures how many predicted positives were correct; recall measures how many actual positives were found. F1 is the harmonic mean of precision and recall. The confusion matrix uses rows for actual classes and columns for predictions, ordered negative then positive. The classification report also includes per-class and aggregate metrics. All are computed on the shared held-out test set.

## Example predictions

Enter any review in the Sentiment Prediction page and the app will load the actual saved model. Example phrasing such as “A clever, moving film with wonderful performances” may yield positive sentiment, while “The story was dull and the performances felt lifeless” may yield negative sentiment. These are usage examples, not claimed evaluation results; outputs depend on the trained model.

## Future improvements

Cross-validation, calibration checks, model explainability, broader domain datasets, multilingual support, transformer model comparisons, and automated data drift monitoring could extend the project.
