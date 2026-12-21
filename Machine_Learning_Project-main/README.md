<div align="center">

# 🛡️ Intelligent Email Spam Detector

**An end-to-end Machine Learning & Full-Stack Web Application for real-time email spam and phishing detection.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

</div>

---

## 📖 Overview

Modern spam and phishing campaigns go far beyond obvious keyword triggers—leveraging subtle structural anomalies, obfuscated links, urgency cues, and linguistic patterns. 

This project implements a complete, leak-free machine learning pipeline paired with a responsive web interface to classify emails in real time, providing instant probability scores and actionable confidence insights.

---

## ✨ Key Features

* **📊 Custom Dataset & Feature Engineering:** Combines NLP text vectorization with domain-specific behavioral and structural email signals (`generate_dataset.py` & `ml_pipeline.py`).
* **🤖 Serialized ML Inference Bundle:** Packages preprocessing steps, vectorizers, and the trained classifier into a single `spam_detector_bundle.joblib` artifact to prevent training-serving skew.
* **⚡ Real-Time Web Interface:** Built with Flask and a clean HTML/CSS/JavaScript frontend for instant email pasting, analysis, and classification feedback.
* **🔒 Leak-Free Pipeline:** Strict train/test separation and reproducible model evaluation.

---

## 🏗️ Project Structure

```text
├── app.py                        # Flask web server & prediction API endpoints
├── generate_dataset.py           # Synthetic & curated email dataset generator
├── ml_pipeline.py                # Feature extraction, model training & evaluation
├── requirements.txt              # Project dependencies
├── README.md                     # Project documentation
├── data/
│   └── emails_dataset.csv        # Training & evaluation dataset
├── models/
│   └── spam_detector_bundle.joblib # Serialized model + preprocessing pipeline
├── static/
│   ├── app.js                    # Frontend interactivity & API calls
│   └── style.css                 # Custom UI styling
└── templates/
    └── index.html                # Main web dashboard interface
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/email-spam-detector.git
cd email-spam-detector
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Regenerate Data & Retrain the Model
If you want to rebuild the dataset or retrain the classifier from scratch:
```bash
python generate_dataset.py
python ml_pipeline.py
```

### 4. Run the Web Application
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:5000`**.

---

## 🛠️ Tech Stack

* **Machine Learning & Data:** Python, Scikit-Learn, Pandas, NumPy, Joblib
* **Backend:** Flask
* **Frontend:** HTML5, CSS3, Vanilla JavaScript

---

