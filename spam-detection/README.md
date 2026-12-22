# Spam Detector

A machine learning model that classifies a message as **Spam** or **Ham** (not spam).

> The model is trained on English SMS messages, so test it with English only.

## Requirements

- Python 3.11 or newer
- An internet connection to install the libraries

## How to Run

Unzip the file and open a terminal inside the `spam-detection` folder.

**1. Install the libraries (once):**

python -m pip install -r requirements.txt

**2. Train the model (once):**

python spam_detection.py

It prints the results and creates `spam_model.joblib` and `confusion_matrix.png`.

**3. Start the interface:**

python -m streamlit run app.py

- If it asks for your email, just press `Enter`.
- If the browser does not open, go to `http://localhost:8501`.
- Type a message and click **Check**.
- To stop, press `Ctrl + C` in the terminal.

## Sample Messages

Message and Expected result

`You won a free prize, call 09061701461` -----> SPAM  
 `see you at lunch tomorrow` -----> HAM

## Files: What Each One Does and Where It Comes From

### Files included in the project

spam_detection.py -----> Cleans the text, then trains and evaluates both models, Project code
app.py -----> Web interface for testing, Project code
sms.tsv -----> Labeled messages the model learns from, SMS Spam Collection (UCI), downloaded from GitHub
requirements.txt -----> List of libraries to install, Project code
README.md -----> This guide, Project code

### Files created while you work

spam_model.joblib -----> The trained model, loaded by the interface. A binary file, not meant to be opened, You run spam_detection.py

confusion_matrix.png -----> Chart of correct and wrong predictions per class, You run spam_detection.py
**pycache** (folder) -----> Python's cached copy of the code for faster loading. Safe to delete, A file imports another, such as app.py

### Optional file

predict.py -----> Test the model from the terminal without the interface. Not in the zip, You create it yourself

## How It Works

Load data --> remove duplicates --> split 80% train / 20% test --> clean text --> TF-IDF --> train Naive Bayes and Logistic Regression --> pick the best by cross-validation.

## Test Results

Naive Bayes:- Accuracy: 98.94%, Precision: 97.62%, Recall: 93.89%, F1: 95.72%
Logistic Regression:- Accuracy: 99.13%, Precision: 98.41%, Recall: 94.66%, F1: 96.50%
