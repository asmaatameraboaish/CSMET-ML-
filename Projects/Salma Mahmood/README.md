# CVision — CV ↔ Job Matching and Ranking

Machine Learning course project, idea 15: match a CV against job descriptions and rank the best fits.

**Student:** Salma Mahmood Mohamed Elsayed

## What it does

The user uploads a CV (PDF, DOCX or pasted text). The system cleans the text, weights it with
TF-IDF, and compares it against 30 job postings across 10 career fields using cosine similarity.
It returns the postings ranked by fit, the skills the CV already covers, and the skills each
posting asks for that the CV does not show. A Naive Bayes classifier assigns the CV to a career
field, and the notebook reports its accuracy on the labelled sample profiles.

## Files

| File | What it is |
| --- | --- |
| `CVision_CV_Job_Matcher.ipynb` | The whole project: dataset, text pipeline, TF-IDF, matching engine, Naive Bayes classifier, evaluation, and the Gradio interface. |
| `CVision_Offline_App.html` | The same matching engine as a single offline web page. Double-click it; it needs no internet and no installation. |
| `CVision_demo.mp4` | A 16-second screen recording of the app in use. |
| `CVision_cover.png` | Project cover image. |

## How to run

**Notebook.** Open `CVision_CV_Job_Matcher.ipynb` in Google Colab, then Runtime → Run all.
The last cell prints a public link; open it and the interface runs there.

**Offline.** Double-click `CVision_Offline_App.html`. Everything runs in the browser.

## Method summary

- Text cleaning: lowercasing, punctuation removal, stopword removal, light stemming.
- Skill dictionary of 128 skills with their aliases, so "sklearn" and "scikit-learn" count as one skill.
- TF-IDF weighting with cosine similarity for the ranking.
- Multinomial Naive Bayes for the career-field classification.
- Evaluation on 10 labelled profiles, reported in the notebook.
