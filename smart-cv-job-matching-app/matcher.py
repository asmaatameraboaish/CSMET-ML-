"""TF-IDF Cosine Similarity matcher and ranking metrics (Precision@K, NDCG@K)."""
import math
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\u0600-\u06FF\+#\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_tokens(text: str) -> set:
    return {w for w in clean_text(text).split() if len(w) > 1}

def precision_at_k(relevances, k: int) -> float:
    rel_k = list(relevances)[:k]
    return float(sum(rel_k) / max(len(rel_k), 1))

def ndcg_at_k(relevances, k: int) -> float:
    rel_k = list(relevances)[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel_k))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0

def rank_candidates(job_desc: str, df: pd.DataFrame, k: int = 3):
    jd_clean = clean_text(job_desc)
    cv_texts = (df["role_title"].fillna("") + " " + df["skills"].fillna("") + " " + df["summary"].fillna("")).apply(clean_text).tolist()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([jd_clean] + cv_texts)
    scores = cosine_similarity(matrix[0:1], matrix[1:])[0]

    jd_tokens = extract_tokens(job_desc)
    ranked = df.copy()
    ranked["cosine_score"] = scores
    ranked["match_percent"] = (scores * 100).round(1)

    matched_list, missing_list = [], []
    for _, row in ranked.iterrows():
        cand_skills = extract_tokens(row["skills"])
        matched = sorted(cand_skills & jd_tokens)
        missing = sorted(jd_tokens & {"python", "sql", "power", "bi", "excel", "tableau", "statistics", "pandas", "etl", "react", "javascript", "nlp", "scikit-learn"} - cand_skills)
        matched_list.append(", ".join(matched) if matched else "—")
        missing_list.append(", ".join(missing) if missing else "—")

    ranked["matched_skills"] = matched_list
    ranked["missing_skills"] = missing_list
    ranked = ranked.sort_values("cosine_score", ascending=False).reset_index(drop=True)

    metrics = {}
    if "relevant_for_data_analyst" in ranked.columns:
        rels = ranked["relevant_for_data_analyst"].tolist()
        metrics = {
            f"Precision@{k}": round(precision_at_k(rels, k), 4),
            f"NDCG@{k}": round(ndcg_at_k(rels, k), 4),
            "Top Cosine Score": round(float(ranked["cosine_score"].iloc[0]), 4),
        }
    return ranked, metrics
