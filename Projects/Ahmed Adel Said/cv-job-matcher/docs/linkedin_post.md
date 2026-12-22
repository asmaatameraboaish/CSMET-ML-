Resume screening is slow. So I built a small tool that ranks CVs for a job description.

Smart CV-Job Matching:
- Reads a job and a pool of CVs
- Scores every CV with TF-IDF similarity plus skill coverage, years of experience, and education
- Ranks the top candidates and shows which required skills each one matches or misses
- Has a simple Streamlit UI to try it on a sample job or your own text

Results on held-out jobs (synthetic data): Precision@5 went from 0.78 with plain cosine similarity to 0.96 with the learned ranker. NDCG@5 went from 0.62 to 0.83.

Stack: Python, scikit-learn, pandas, Streamlit.

Honest note: the data is synthetic, so the numbers show the pipeline works, not real hiring accuracy. A tool like this should support recruiters, not replace their judgment.

Code and README: [GitHub link]

#MachineLearning #NLP #Python #DataScience #Recruiting
