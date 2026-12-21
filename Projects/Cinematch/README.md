# CineMatch — Smart Movie Recommendation System

CineMatch is a reproducible MovieLens 1M recommendation-system project. It uses real MovieLens ratings and genres, not hard-coded recommendation lists.

## Implemented approaches

- **Popularity baseline:** Bayesian-adjusted mean ratings computed only from training interactions.
- **Collaborative filtering:** `scikit-surprise`'s `SVD`, a biased matrix-factorisation model learned through stochastic gradient descent. It estimates \(\hat r_{ui}=\mu+b_u+b_i+q_i^Tp_u\).
- **Content based:** `TfidfVectorizer` on pipe-delimited MovieLens genre tokens and cosine similarity against a centered (`rating - 3`) weighted user profile.
- **Hybrid:** normalized SVD score (`clip((prediction - 1)/4, 0, 1)`) blended with the content score. The blend weight is selected on validation data, never the test set.

For a new local profile the system intentionally does **not** use SVD: it uses its saved ratings to build a content profile immediately. Local changes are saved in SQLite and do not retrain the persisted SVD automatically.

## Setup and execution

The verified project environment is `.venv` on Python 3.13.7. `scikit-surprise` 1.1.5, Streamlit 1.68.0, and all required dependencies are installed there.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_data.py
python scripts/generate_eda.py
python scripts/train_models.py
python scripts/evaluate_models.py
pytest -q
python scripts/verify_project.py
& ".\.venv\Scripts\python.exe" -m streamlit run ".\app.py"
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_data.py
python scripts/generate_eda.py
python scripts/train_models.py
python scripts/evaluate_models.py
pytest -q
python scripts/verify_project.py
python -m streamlit run app.py
```

If the download script cannot reach GroupLens, download `ml-1m.zip` from [the official MovieLens 1M page](https://grouplens.org/datasets/movielens/1m/), extract it, and place `ratings.dat`, `movies.dat`, and `users.dat` in `data/raw/ml-1m/`.

Use `python scripts/train_models.py --fast` only as a plumbing check. Its validation ranking metrics are a 100-user sample and must not be used as final results. The latest persisted artifacts were selected using **all 5,785 eligible validation users**. The final evaluator ran on **all 5,982 eligible chronological test users**.

## Project layout

```text
app.py                       Streamlit application (loads saved artifacts only)
src/                         validation, preprocessing, models, metrics, SQLite layer
scripts/download_data.py     official GroupLens acquisition
scripts/train_models.py      validation-only selection and artifact persistence
scripts/evaluate_models.py   held-out test evaluation
data/raw/ml-1m/              official raw data (gitignored)
data/processed/              clean data and chronological splits
artifacts/                   saved models, metadata, results, charts
database/cinematch.sqlite3   local profiles, ratings, and watchlists
tests/                       automated unit tests
notebooks/                   executable EDA/preprocessing/training/evaluation notebooks
report/                      academic report and PDF-generation helper
presentation/                deck generation helper
```

## Methodology and safeguards

Interactions are ordered by timestamp per user: earliest 70% train, next 10% validation, latest 20% test. Users with fewer than five interactions remain in training because they cannot produce a meaningful temporal holdout. Duplicate user/movie records, if present, are resolved deterministically by retaining the latest timestamp; invalid ratings and unknown IDs are counted in persisted metadata.

Hyperparameter settings are selected by validation NDCG@10. The chosen configuration is then refit on train+validation, and test is evaluated once. Relevant items are held-out ratings >= 4. `evaluate_models.py` records RMSE and MAE for SVD, plus Precision@10, Recall@10, NDCG@10, and catalog coverage for every ranker in `artifacts/evaluation_results.json`. The hybrid is a ranking blend, so RMSE and MAE are deliberately reported as not applicable.

Latest complete chronological-test results:

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|
| Popularity | 0.0526 | 0.0283 | 0.0592 | 2.42% |
| Content | 0.0121 | 0.0109 | 0.0141 | 34.64% |
| SVD | 0.0476 | 0.0265 | 0.0546 | 30.67% |
| Hybrid (α=0.8) | 0.0450 | 0.0307 | 0.0527 | 37.65% |

SVD's held-out rating-prediction RMSE is **0.9028** and MAE is **0.7054**. Popularity has the highest NDCG@10 in this experiment; hybrid improves recall and catalog coverage but does not automatically outperform either individual model.

The interface includes searching, genre filtering, demo-user recommendations, local onboarding and ratings, similar movies, watchlists, rating history, and an evaluation dashboard.

## Product upgrade: strategy selection and modern discovery

The Recommendations page now exposes five explicit strategies for both profile types:

- Automatic Recommendation
- Collaborative Filtering (SVD)
- Content-Based Filtering
- Hybrid Recommendation
- Popularity-Based Recommendation

MovieLens demonstration users have trained SVD factors. A local profile with at least five ratings on known 1M items can use a **regularized SVD fold-in**: CineMatch holds trained item factors fixed and estimates only that new profile's user bias and latent vector. It does not retrain SVD on every rating. Hybrid uses fold-in plus content for eligible local profiles. With fewer than five known ratings, the UI identifies and uses a content fallback.

Modern discovery is an optional, separate catalog:

```powershell
& ".\.venv\Scripts\python.exe" scripts\download_expanded_catalog.py
& ".\.venv\Scripts\python.exe" scripts\build_expanded_catalog.py
```

The official MovieLens 32M metadata build integrates `movies.csv` and `links.csv` only. It currently provides 87,585 titles through 2023, including 50,320 after 2000 and 33,892 after 2010. The build matches only unambiguous normalized title-and-year pairs to the 1M catalog (3,397 currently mapped). External IDs from 32M are retained. This does **not** train or alter the 1M SVD benchmark: unknown expanded movies receive content-based discovery/similarity or an explicit content fallback, never an invented collaborative prediction. A full 32M collaborative model is intentionally not trained because it would be a distinct, expensive benchmark.

Movie posters are optional; the interface uses a purpose-built visual placeholder without external credentials. To add a TMDb integration in a future extension, copy `.env.example` to `.env` and set `TMDB_API_KEY`; do not commit the key.

## Troubleshooting

- `ModuleNotFoundError: surprise`: install from a Python 3.11/3.12 virtual environment, then rerun `pip install -r requirements.txt`.
- Missing model artifacts: run download and training before Streamlit; app startup deliberately never trains models.
- Slow evaluation: `src.metrics` prepares the SVD catalog once and vectorizes scoring by user. A complete all-user evaluation completed in this verified environment; `--max-users 100` remains diagnostic only.
- Empty content recommendations: add at least one rating above 3; centered weights require a positive preference.
- SVD fold-in unavailable: add five ratings for movies in the 1M catalog. The UI will use a clearly labelled content fallback until enough known-item ratings exist.
- Modern titles unavailable: run the two expanded-catalog commands above. The baseline 1M application remains usable without them.

## Limitations

MovieLens 1M offers titles and genres, not plots, cast, or director data, so content representations are intentionally genre-only. Collaborative predictions for demo users are based on the offline training snapshot. Local profiles use content immediately and may use SVD fold-in after five ratings on known 1M items; their feedback still does not update global item factors until a deliberate retraining cycle.

The expanded 32M catalog adds modern titles for browsing and genre-driven recommendations, but it is not a replacement collaborative dataset. Only validated 1M factors produce SVD scores. CineMatch maps records conservatively and flags the coverage limitation rather than treating MovieLens IDs from different releases as interchangeable.

## Data citation

F. Maxwell Harper and Joseph A. Konstan, “The MovieLens Datasets: History and Context,” *ACM TIIS*, 2015. https://doi.org/10.1145/2827872

