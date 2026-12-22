# Spam Message Detection

A Python machine-learning project that classifies SMS messages as **Spam** or **Ham**.

## Features
- Downloads the public UCI SMS Spam Collection dataset automatically.
- Uses TF-IDF to convert message text into numerical features.
- Trains and compares Multinomial Naive Bayes and Logistic Regression.
- Reports Accuracy, Precision, Recall, F1-score, classification report, and confusion matrix.
- Saves the best model and provides a simple Tkinter desktop GUI.

## Requirements
- Python 3.9 or newer
- Internet connection for the first dataset download

## Setup (Windows)
Open a terminal in this project folder and run:

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

## Train and evaluate
```bash
py train.py
```

The first run downloads the dataset into `data/`. The trained model is saved to `models/spam_classifier.joblib`, and metrics are saved to `evaluation_results.csv`.

## Run the GUI
After training:

```bash
py app.py
```

Enter a message, then click **Classify Message**.

## Project workflow
1. Load labeled messages.
2. Split data into training and test sets (80% / 20%).
3. Convert text into TF-IDF features.
4. Train both classifiers.
5. Evaluate each model on the same test set.
6. Save the model with the higher Spam F1-score.
7. Load the model in the GUI to classify new messages.

## Evaluation metrics
- **Accuracy:** fraction of all predictions that are correct.
- **Precision:** among messages predicted as Spam, how many really are Spam.
- **Recall:** among actual Spam messages, how many the model detects.
- **F1-score:** harmonic mean of Precision and Recall.

## Dataset
UCI Machine Learning Repository — SMS Spam Collection:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Important note
This is an educational classifier. It may make mistakes, and a prediction should not be treated as proof that a message is safe or fraudulent.
