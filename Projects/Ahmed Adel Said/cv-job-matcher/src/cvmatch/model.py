"""Ranker: TF-IDF cosine baseline and a learned model on pair features."""
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from .features import fit_tfidf, matrix, FEATURES


class Matcher:
    def __init__(self):
        self.tfidf = None
        self.clf = None

    def fit(self, cvs, jobs, labels):
        self.tfidf = fit_tfidf(list(cvs.text) + list(jobs.text))
        X, y = [], []
        lab = labels.set_index(["job_id", "cv_id"]).relevance
        for job in jobs.to_dict("records"):
            X.append(matrix(self.tfidf, cvs, job))
            y.extend((lab.loc[job["job_id"]].loc[cvs.cv_id] >= 2).astype(int).tolist())
        self.clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
        self.clf.fit(np.vstack(X), np.array(y))
        return self

    def score(self, cvs, job):
        """Shortlist probability for each CV (learned model)."""
        return self.clf.predict_proba(matrix(self.tfidf, cvs, job))[:, 1]

    def baseline_score(self, cvs, job):
        """Plain TF-IDF cosine similarity."""
        return matrix(self.tfidf, cvs, job)[:, 0]

    def explain(self, cv, job):
        from .features import pair_features
        sk = set(cv["skills"].split(";"))
        req, pref = set(job["required"].split(";")), set(job["preferred"].split(";"))
        return {"matched_required": sorted(sk & req), "missing_required": sorted(req - sk),
                "matched_preferred": sorted(sk & pref)}

    def feature_importance(self):
        return dict(sorted(zip(FEATURES, self.clf.feature_importances_), key=lambda kv: -kv[1]))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
