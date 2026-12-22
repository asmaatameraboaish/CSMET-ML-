"""Generate data, train, evaluate on held-out jobs, save model and report."""
import json
import os
import sys
import pandas as pd
sys.path.insert(0, "src")
from cvmatch.data_gen import generate
from cvmatch.model import Matcher
from cvmatch.evaluate import evaluate


def main():
    os.makedirs("data", exist_ok=True); os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
    cvs, jobs, labels = generate("data")
    # Split by JOB so the test jobs are never seen during training.
    test_jobs = jobs.sample(frac=0.25, random_state=1)
    train_jobs = jobs.drop(test_jobs.index)
    m = Matcher().fit(cvs, train_jobs, labels[labels.job_id.isin(train_jobs.job_id)])
    res = evaluate(m, cvs, test_jobs, labels[labels.job_id.isin(test_jobs.job_id)])
    res["n_cvs"], res["n_train_jobs"], res["n_test_jobs"] = len(cvs), len(train_jobs), len(test_jobs)
    res["feature_importance"] = m.feature_importance()
    json.dump(res, open("reports/metrics.json", "w"), indent=2)
    m.save("models/matcher.joblib")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
