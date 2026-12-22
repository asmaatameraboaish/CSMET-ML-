"""Synthetic CV / job / label generator.

All data is generated. No real person's CV is used. Labels simulate a recruiter's
graded decision (0 reject, 1 weak, 2 shortlist, 3 strong) from skill fit and
experience, plus random noise so the task is not trivially solvable.
"""
import random
import numpy as np
import pandas as pd
from .skills import ROLES

EDU = ["High School", "Bachelor", "Master", "PhD"]
FIRST = ["Omar", "Sara", "Youssef", "Mona", "Khaled", "Nour", "Hassan", "Laila", "Tarek", "Dina",
         "Mahmoud", "Salma", "Karim", "Heba", "Ali", "Rana", "Mostafa", "Yasmin", "Adam", "Farida"]
LAST = ["Said", "Hamed", "Mansour", "Fahmy", "Nabil", "Saleh", "Aziz", "Gamal", "Ibrahim", "Soliman"]
CV_TEMPLATES = [
    "{role_hint} with {yrs} years of experience. Skills: {skills}. Education: {edu}.",
    "Experienced {role_hint}. Worked on projects using {skills}. {yrs} years in the field. {edu} degree.",
    "{edu} graduate. {yrs} years building software. Tools and technologies: {skills}.",
]
JOB_TEMPLATES = [
    "We are hiring a {role}. Required: {req}. Nice to have: {pref}. Minimum {yrs} years of experience.",
    "{role} needed. You must know {req}. Bonus skills: {pref}. At least {yrs} years of experience.",
]


def make_jobs(n, rng):
    roles = list(ROLES)
    rows = []
    for i in range(n):
        role = roles[i % len(roles)]
        pool = ROLES[role]
        req = rng.sample(pool["core"], k=min(len(pool["core"]), rng.randint(4, 6)))
        pref = rng.sample(pool["extra"], k=rng.randint(2, 3))
        yrs = rng.choice([0, 1, 2, 3, 5])
        text = rng.choice(JOB_TEMPLATES).format(role=role, req=", ".join(req), pref=", ".join(pref), yrs=yrs)
        rows.append(dict(job_id=i, title=role, required=";".join(req), preferred=";".join(pref),
                         min_years=yrs, text=text))
    return pd.DataFrame(rows)


def make_cvs(n, rng):
    roles = list(ROLES)
    rows = []
    for i in range(n):
        role = rng.choice(roles)
        pool = ROLES[role]
        n_core = rng.randint(2, len(pool["core"]))
        skills = rng.sample(pool["core"], n_core) + rng.sample(pool["extra"], rng.randint(0, 3))
        if rng.random() < 0.35:  # skills from another field
            other = ROLES[rng.choice(roles)]
            skills += rng.sample(other["core"], rng.randint(1, 3))
        skills = sorted(set(skills))
        yrs = int(max(0, np.random.default_rng(rng.randint(0, 10**6)).normal(3.5, 2.5)))
        edu = rng.choices(EDU, weights=[1, 6, 2, 0.5])[0]
        text = rng.choice(CV_TEMPLATES).format(role_hint=role, yrs=yrs, skills=", ".join(skills), edu=edu)
        rows.append(dict(cv_id=i, name=f"{rng.choice(FIRST)} {rng.choice(LAST)}", skills=";".join(skills),
                         years=yrs, education=edu, text=text))
    return pd.DataFrame(rows)


def make_labels(cvs, jobs, rng, noise=0.12):
    """Graded relevance for every (cv, job) pair."""
    rows = []
    for _, j in jobs.iterrows():
        req, pref = set(j.required.split(";")), set(j.preferred.split(";"))
        for _, c in cvs.iterrows():
            s = set(c.skills.split(";"))
            score = 0.65 * len(s & req) / len(req) + 0.15 * len(s & pref) / len(pref)
            score += 0.15 * min(1.0, c.years / max(1, j.min_years)) + 0.05 * (c.education != "High School")
            score += rng.gauss(0, noise)
            rel = 0 if score < 0.45 else 1 if score < 0.65 else 2 if score < 0.85 else 3
            rows.append(dict(cv_id=c.cv_id, job_id=j.job_id, relevance=rel))
    return pd.DataFrame(rows)


def generate(out_dir="data", n_cvs=400, n_jobs=40, seed=42):
    rng = random.Random(seed)
    cvs, jobs = make_cvs(n_cvs, rng), make_jobs(n_jobs, rng)
    labels = make_labels(cvs, jobs, rng)
    cvs.to_csv(f"{out_dir}/cvs.csv", index=False)
    jobs.to_csv(f"{out_dir}/jobs.csv", index=False)
    labels.to_csv(f"{out_dir}/labels.csv", index=False)
    return cvs, jobs, labels
