# Autism Screening Classification

A small machine-learning project that predicts the outcome of an autism screening questionnaire from a person's answers to its ten items, using Logistic Regression.

## What the questionnaire is
The AQ-10 (Autism Spectrum Quotient, 10 items) is a short screening questionnaire. Each of its ten items is answered with 0 or 1, and the total score is used as an indicator that a person may need a specialist assessment. It is a screening tool, not a diagnosis.

## How it works
- Each record holds the ten item answers plus the person's age.
- The data is split into 80% training and 20% test.
- Logistic Regression is trained on the training set.
- The model is evaluated with accuracy and F1-score, and a confusion matrix is printed.

## Result
Accuracy 1.000 and F1 1.000 on the test set. The score is high because the screening outcome is calculated from the same ten items, so the model learns the scoring rule rather than anything clinical.

## Run
```bash
pip install pandas scikit-learn
python ml_project.py
```
