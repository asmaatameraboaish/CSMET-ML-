# Spam Detector

A web app that tells you if a message is spam or not.

You paste a message, and the app answers with one of two labels: **spam**, or **ham** which means a normal, safe message. Next to the answer you also see a confidence percentage, so you know how sure the model is about its decision. Every message you check is kept in a history list on the side, so you can look back at your previous checks without typing them again.

## Gmail inbox scan

The app can also connect to your Gmail account and check your inbox for you. After connecting, you choose how many of your latest emails to scan, and the app classifies each one as spam or ham. You get a summary at the top, like how many emails were scanned and how many of them are spam, and you can filter the list to see only the spam or only the ham emails.

The Gmail access is read-only. The app never sends, deletes, or changes anything in your inbox, it only reads the emails and classifies them locally with its own model.

## How the model works

Behind the scenes there is a machine learning model trained on example messages, some spam and some normal. When you send a message, the model reads the words in it and looks for patterns. Spam messages usually share certain words and phrases, like offers, prizes, and urgent calls to action, while normal messages sound like everyday conversation.

To do this, the text is first converted into numbers using **TF-IDF**, which gives more weight to the words that actually matter in a message. Then a **Naive Bayes** classifier makes the final decision. The project also supports **Logistic Regression** as an alternative classifier, so the two can be compared. The model is evaluated with accuracy, precision, recall, and F1 score to measure how well it separates spam from ham.

## The two parts of the project

The project is split into two parts, each on its own branch in this repo:

- **Frontend** — the user interface, built with React and Vite. This is where you paste messages, see results and history, and use the Gmail inbox tab.
- **Backend** — a Flask API that holds the trained model. It receives the message from the frontend, runs it through the model, and sends back the label and confidence. It also handles the Gmail connection and inbox scanning.

## Tech stack

React, Vite, Flask, scikit-learn, Gmail API
