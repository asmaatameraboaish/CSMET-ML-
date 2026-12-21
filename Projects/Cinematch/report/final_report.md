# CineMatch: Smart Movie Recommendation System

## Abstract

CineMatch is an offline-trained movie recommendation application built on the GroupLens MovieLens 1M dataset. It compares a popularity baseline, biased SVD matrix factorisation, TF-IDF/cosine genre recommendations, and a score-normalized hybrid. The final pipeline selected hyperparameters over all eligible validation users and evaluated the chosen artifacts on an untouched chronological test split.

## Problem and objectives

The problem is to rank unseen movies for an existing user while serving new users who have no collaborative history. The objectives are leakage-safe evaluation, interpretable genre-based content recommendation, a trained collaborative model, and a usable local application.

## Data and preprocessing

The source is MovieLens 1M: ratings (`UserID::MovieID::Rating::Timestamp`), movies (title and pipe-delimited genres), and users. The loader reads the double-colon files with Latin-1 movie title encoding, validates rating range and referential integrity, and preserves timestamps. If repeated user/movie pairs appear, the newest timestamp is retained and counted. Genres remain intact: `Film-Noir` and `Sci-Fi` are individual tokens.

Each user's ratings are sorted chronologically. The earliest 70% are training data, the next 10% validation data, and the latest 20% untouched test data. Users with fewer than five interactions are retained in training only. This avoids using future feedback to make a past recommendation.

The validated input contained 1,000,209 ratings from 6,040 users and 3,883 catalog movies. No invalid ratings, unknown references, or duplicate user/movie pairs were found. Of the catalog, 3,706 movies had at least one rating. The mean rating was 3.5816 and observed-matrix sparsity was 95.53%. `scripts/generate_eda.py` writes reproducible statistics plus rating, activity, genre, and rating-count visualizations to `artifacts/`.

## Methods

### Collaborative filtering

The model uses `surprise.SVD`, which is biased matrix factorisation optimized with stochastic gradient descent—not a direct classical SVD of a filled-in rating matrix. It estimates

\[ \hat r_{ui}=\mu+b_u+b_i+q_i^T p_u. \]

Here \(\mu\) is the global mean, \(b_u\) and \(b_i\) are user/item tendencies, and \(p_u\), \(q_i\) are learned latent vectors. The experiment begins with 100 factors, 30 epochs, learning rate 0.005, regularization 0.02, and random state 42. A validation comparison selects the configuration by NDCG@10.

### Content-based filtering

`TfidfVectorizer` maps real MovieLens genre tokens to sparse feature vectors. A user's vector is the normalized weighted combination of rated movie vectors, with centered weights `rating - 3`; no plot, cast, or keyword data are invented. Recommendations use cosine similarity, exclude already-rated movies, and explain themselves through shared genre evidence.

### Hybrid and cold start

The hybrid combines `alpha * clip((SVD - 1)/4, 0, 1) + (1-alpha) * content_score`. Alpha is selected from 0.9 through 0.4 on validation data only. New local users receive content recommendations after they rate liked movies; their data is stored in SQLite and does not silently alter the frozen SVD model.

## Architecture

```text
GroupLens files -> validation/temporal split -> SVD + TF-IDF + baseline artifacts
                                               -> recommendation service -> Streamlit UI
Local profile -> SQLite ratings/watchlist -> content cold-start service -> Streamlit UI
```

## Evaluation

Relevant items are held-out ratings >= 4. The evaluator averages Precision@10, Recall@10, and NDCG@10 by eligible user, excludes every movie in that user's train-plus-validation history, and measures unique recommended catalog items for coverage. RMSE and MAE apply only to the SVD 1–5 rating predictor. Hybrid is a ranking blend, not a calibrated star-rating predictor, so hybrid RMSE/MAE are not applicable.

The all-user validation comparison covered 5,785 users. It selected 100 latent factors, 30 epochs, learning rate 0.005, regularization 0.02, random state 42, and hybrid α=0.8. The final chronological test covered 5,982 eligible users:

| Recommender | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
|---|---:|---:|---:|---:|
| Popularity baseline | 0.0526 | 0.0283 | 0.0592 | 2.42% |
| Content TF-IDF | 0.0121 | 0.0109 | 0.0141 | 34.64% |
| Collaborative SVD | 0.0476 | 0.0265 | 0.0546 | 30.67% |
| Hybrid α=0.8 | 0.0450 | 0.0307 | 0.0527 | 37.65% |

SVD achieved RMSE 0.9028 and MAE 0.7054. Popularity led NDCG@10, while the hybrid increased recall and coverage. The limited genre-only content representation plausibly explains the weak content ranker and why blending it did not improve NDCG.

## Application features

The Streamlit application provides movie search, genre filters, demo-user hybrid recommendations, local profile onboarding, rating updates, rating history, content-based similar movies, persistent watchlist add/remove operations, and a metrics dashboard. Models are loaded from saved artifacts and never retrained on application startup. A direct interpreter launch and Streamlit health endpoint check returned HTTP 200 during final validation.

## Product extension: strategy selection, SVD fold-in, and modern discovery

The product interface exposes Automatic, Collaborative Filtering (SVD), Content-Based, Hybrid, and Popularity strategies. It never silently substitutes Hybrid for a user-selected method. Existing MovieLens users use their learned SVD representation. A local profile can use SVD only after at least five ratings map to trained 1M item factors. CineMatch then estimates a user bias and latent vector through regularized least squares while keeping global mean, item biases, and item factors fixed:

\[ \min_{b_u,p_u}\sum_i(r_{ui}-\mu-b_i-b_u-q_i^Tp_u)^2+\lambda_b b_u^2+\lambda_p ||p_u||^2. \]

This is a fold-in estimate, not a retrained collaborative model. Local Hybrid combines fold-in SVD and content when fold-in is eligible; otherwise the interface names the content fallback and its reason.

MovieLens 32M metadata is integrated as an optional discovery catalog, separate from the academic 1M benchmark. The build contains 87,585 movies through 2023, with 50,320 titles after 2000 and 33,892 after 2010. It keeps MovieLens, IMDb, and TMDb IDs where present. Because 1M lacks external identifiers, mapping uses only unambiguous normalized title-and-year matches, producing 3,397 1M links. Unmapped modern items support genre-based content discovery and Similar Movies, but never receive fabricated 1M SVD predictions. A separate 32M collaborative experiment was deliberately not started because it would require a computationally distinct training and evaluation protocol.

## Limitations and future work

MovieLens 1M content has only title and genres, so content similarity is limited. Offline SVD cannot immediately fold new local ratings into its latent factors. Future work can add a governed metadata source, diversity-aware reranking, and periodic retraining.

## References

1. Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM TIIS*. https://doi.org/10.1145/2827872
2. GroupLens Research. MovieLens 1M Dataset. https://grouplens.org/datasets/movielens/1m/
3. Surprise documentation. https://surprise.readthedocs.io/
4. scikit-learn documentation: TF-IDF and cosine similarity. https://scikit-learn.org/

