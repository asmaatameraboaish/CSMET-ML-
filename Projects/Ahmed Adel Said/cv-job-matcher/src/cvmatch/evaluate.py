"""Evaluate rankers on held-out jobs."""
import numpy as np
from .metrics import precision_at_k, ndcg_at_k


def evaluate(matcher, cvs, jobs, labels, ks=(5, 10)):
    lab = labels.set_index(["job_id", "cv_id"]).relevance
    res = {"baseline_tfidf": {}, "learned_model": {}}
    cos_pos = []
    for name, fn in [("baseline_tfidf", matcher.baseline_score), ("learned_model", matcher.score)]:
        per_k = {f"P@{k}": [] for k in ks} | {f"NDCG@{k}": [] for k in ks}
        for job in jobs.to_dict("records"):
            s = fn(cvs, job)
            order = np.argsort(-s)
            rels = lab.loc[job["job_id"]].loc[cvs.cv_id.values[order]].values
            for k in ks:
                per_k[f"P@{k}"].append(precision_at_k(rels, k))
                per_k[f"NDCG@{k}"].append(ndcg_at_k(rels, k))
        res[name] = {m: float(np.mean(v)) for m, v in per_k.items()}
    # mean cosine similarity of the top-5 returned CVs (metric named in the project brief)
    cos = []
    for job in jobs.to_dict("records"):
        s = matcher.baseline_score(cvs, job)
        cos.append(np.sort(s)[::-1][:5].mean())
    res["mean_top5_cosine"] = float(np.mean(cos))
    return res
