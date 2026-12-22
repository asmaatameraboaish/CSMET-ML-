# Movie Recommendation System

نظام ترشيح أفلام يدعم واجهة ثنائية اللغة (العربية RTL / الإنجليزية LTR) ومقارنة بين ثلاث خوارزميات:
- **Content-Based Filtering** (TF-IDF + Cosine Similarity)
- **Collaborative Filtering** (TruncatedSVD)
- **Hybrid** (دمج النموذجين)

## Dataset
MovieLens (`ml-latest-small`) — ضع `movies.csv` و`ratings.csv` داخل مجلد `data/`.

## Run Locally
1. تفعيل البيئة:
   ```powershell
   .\.venv\Scripts\activate
