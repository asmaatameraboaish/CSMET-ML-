"""Streamlit UI: paste a job, get ranked CVs with a skill breakdown."""
import sys
import pandas as pd
import streamlit as st
sys.path.insert(0, "src")
from cvmatch.model import Matcher
from cvmatch.skills import extract_skills

st.set_page_config(page_title="CV-Job Matcher", layout="wide")
st.title("Smart CV-Job Matching")
st.caption("Ranks candidate CVs for a job. Demo data is synthetic.")


@st.cache_resource
def load():
    return Matcher.load("models/matcher.joblib"), pd.read_csv("data/cvs.csv")


matcher, cvs = load()
jobs = pd.read_csv("data/jobs.csv")
mode = st.sidebar.radio("Job source", ["Pick a sample job", "Write my own"])
k = st.sidebar.slider("Top K", 3, 20, 10)

if mode == "Pick a sample job":
    row = jobs.iloc[st.sidebar.selectbox("Job", range(len(jobs)), format_func=lambda i: f"{i}: {jobs.title[i]}")]
    job = row.to_dict()
else:
    text = st.text_area("Job description", "We need a Backend Developer. Required: python, django, sql, docker, git. "
                        "Nice to have: redis, aws. Minimum 2 years of experience.", height=140)
    sk = sorted(extract_skills(text))
    req = sk[: max(1, len(sk) * 2 // 3)]
    job = dict(job_id=-1, title="Custom job", required=";".join(req), preferred=";".join(sk[len(req):]),
               min_years=st.sidebar.number_input("Min years", 0, 15, 2), text=text)
    st.write("Detected skills:", ", ".join(sk) or "none")

st.subheader(job["title"])
st.write(job["text"])
scores = matcher.score(cvs, job)
out = cvs.assign(match=scores, cosine=matcher.baseline_score(cvs, job)).sort_values("match", ascending=False).head(k)
st.dataframe(out[["name", "match", "cosine", "years", "education", "skills"]].style.format(
    {"match": "{:.0%}", "cosine": "{:.2f}"}), use_container_width=True)
st.subheader("Why they matched")
for _, r in out.head(5).iterrows():
    e = matcher.explain(r.to_dict(), job)
    st.markdown(f"**{r['name']}** ({r.match:.0%}): matched {', '.join(e['matched_required']) or '-'}; "
                f"missing {', '.join(e['missing_required']) or 'nothing'}")
