"""Pair features for a (CV, job) combination."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .skills import extract_skills

EDU_RANK = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
FEATURES = ["cosine", "req_coverage", "pref_coverage", "n_req_missing", "years_ratio", "edu_rank", "skill_jaccard"]


def fit_tfidf(texts):
    return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                           token_pattern=r"(?u)\b[\w+#.]+\b").fit(texts)


def pair_features(tfidf, cv, job):
    """cv and job are dict-like rows. Returns a list in FEATURES order."""
    v = tfidf.transform([cv["text"], job["text"]])
    cos = float((v[0].multiply(v[1])).sum())  # rows are L2-normalised
    cv_sk = set(cv["skills"].split(";")) if cv.get("skills") else extract_skills(cv["text"])
    req, pref = set(job["required"].split(";")), set(job["preferred"].split(";"))
    union = cv_sk | req | pref
    return [
        cos,
        len(cv_sk & req) / len(req),
        len(cv_sk & pref) / len(pref) if pref else 0.0,
        len(req - cv_sk),
        min(2.0, cv["years"] / max(1, job["min_years"])),
        EDU_RANK.get(cv["education"], 1),
        len(cv_sk & (req | pref)) / len(union) if union else 0.0,
    ]


def matrix(tfidf, cvs, job):
    return np.array([pair_features(tfidf, c, job) for c in cvs.to_dict("records")])
