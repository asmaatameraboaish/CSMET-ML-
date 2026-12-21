"""
Machine Learning Pipeline for Email Spam Detection.
Includes:
- Bilingual (Arabic + English) Text Preprocessing
- TF-IDF Feature Extraction (Unigrams + Bigrams)
- Multinomial Naive Bayes & Logistic Regression Training
- Comprehensive Evaluation (Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix)
- Token-level Feature Attribution / Explainability for GUI highlighting
"""

import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB

from generate_dataset import DATA_PATH, generate_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ARTIFACT_PATH = os.path.join(BASE_DIR, "models", "spam_detector_bundle.joblib")

ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "i", "me", "my", "myself", "we", "our", "ours",
    "you", "your", "yours", "he", "him", "his", "she", "her", "it", "its", "they",
    "them", "their", "this", "that", "these", "those", "am", "as", "until", "also",
}

ARABIC_STOPWORDS = {
    "في", "من", "الى", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "لا", "لم", "لن", "ان", "أن", "إن", "كان",
    "كانت", "يكون", "تكون", "هو", "هي", "هم", "نحن", "انا", "أنا", "انت", "أنت",
    "انتم", "كم", "كل", "بعض", "او", "أو", "ثم", "حتى", "بل", "قد", "لقد", "يا",
    "اي", "أي", "بين", "فوق", "تحت", "امام", "أمام", "خلف", "بعد", "قبل", "عند",
    "منذ", "خلال", "حول", "ضد", "نحو", "لدى", "به", "بها", "فيها", "فيه", "عليه",
    "عليها", "منه", "منها", "له", "لها", "لهم", "بكل", "فقط", "جدا", "جداً",
}

ALL_STOPWORDS = ENGLISH_STOPWORDS | ARABIC_STOPWORDS

URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
HTML_REGEX = re.compile(r"<[^>]+>")
CURRENCY_REGEX = re.compile(r"(\$\s?\d[\d,\.]*|\d[\d,\.]*\s?\$|€\s?\d+|£\s?\d+)")
NUMBER_REGEX = re.compile(r"\b\d[\d,\.]*\b")
ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
NON_WORD_REGEX = re.compile(r"[^\w\s\u0600-\u06FF]", re.UNICODE)
MULTISPACE_REGEX = re.compile(r"\s+")


def normalize_arabic(text: str) -> str:
    """Normalize common Arabic character variants and strip diacritics/tatweel."""
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"ة\b", "ه", text)
    return text


def preprocess_with_details(raw_text: str) -> Dict[str, Any]:
    """
    Clean and normalize email text while capturing metadata for GUI visualization.
    """
    if not isinstance(raw_text, str):
        raw_text = str(raw_text or "")

    urls_found = URL_REGEX.findall(raw_text)
    emails_found = EMAIL_REGEX.findall(raw_text)
    currencies_found = CURRENCY_REGEX.findall(raw_text)
    exclamation_count = raw_text.count("!")

    text = HTML_REGEX.sub(" ", raw_text)
    text = URL_REGEX.sub(" urltoken ", text)
    text = EMAIL_REGEX.sub(" emailtoken ", text)
    text = CURRENCY_REGEX.sub(" currencytoken ", text)
    text = NUMBER_REGEX.sub(" numtoken ", text)

    text = text.lower()
    text = normalize_arabic(text)
    text = NON_WORD_REGEX.sub(" ", text)
    text = MULTISPACE_REGEX.sub(" ", text).strip()

    raw_tokens = text.split()
    removed_stopwords = []
    filtered_tokens = []
    for tok in raw_tokens:
        if len(tok) <= 1:
            continue
        if tok in ALL_STOPWORDS:
            removed_stopwords.append(tok)
        else:
            filtered_tokens.append(tok)

    if exclamation_count >= 2:
        filtered_tokens.append("multiexclaimtoken")

    cleaned_text = " ".join(filtered_tokens)
    has_arabic = any("\u0600" <= ch <= "\u06FF" for ch in raw_text)

    return {
        "original_length": len(raw_text),
        "raw_token_count": len(raw_tokens),
        "clean_token_count": len(filtered_tokens),
        "cleaned_text": cleaned_text,
        "tokens": filtered_tokens,
        "removed_stopwords": list(dict.fromkeys(removed_stopwords))[:15],
        "signals": {
            "urls_detected": len(urls_found),
            "emails_detected": len(emails_found),
            "currency_mentions": len(currencies_found),
            "exclamation_marks": exclamation_count,
            "detected_language": "Arabic / عربي" if has_arabic else "English / إنجليزي",
        },
    }


def preprocess_text(raw_text: str) -> str:
    return preprocess_with_details(raw_text)["cleaned_text"]


def parse_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Parse flexible CSV formats (UTF-8 or Latin-1, e.g. Kaggle SMS Spam Collection v1,v2 or label,text).
    """
    df = None
    for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
            break
        except Exception:
            continue
    if df is None or df.empty:
        raise ValueError("تعذر قراءة ملف CSV أو أن الملف فارغ.")

    cols_lower = {c.lower().strip(): c for c in df.columns}
    label_col = None
    text_col = None

    for candidate in ("label", "category", "v1", "type", "class", "spam", "target"):
        if candidate in cols_lower:
            label_col = cols_lower[candidate]
            break

    for candidate in ("text", "message", "body", "email", "content", "v2", "sms"):
        if candidate in cols_lower:
            text_col = cols_lower[candidate]
            break

    if label_col is None or text_col is None:
        if len(df.columns) >= 2:
            label_col, text_col = df.columns[0], df.columns[1]
        else:
            raise ValueError("يجب أن يحتوي ملف CSV على عمود للتصنيف (label) وعمود لنص الرسالة (text).")

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str).fillna("").str.strip()

    def map_label(val: Any) -> Optional[str]:
        s = str(val).strip().lower()
        if s in ("spam", "1", "true", "yes", "مزعج", "مزعجة", "سبام"):
            return "spam"
        if s in ("ham", "0", "false", "no", "normal", "طبيعي", "طبيعية", "هام"):
            return "ham"
        return None

    out["label"] = df[label_col].apply(map_label)
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 2].reset_index(drop=True)

    if len(out) < 20 or out["label"].nunique() < 2:
        raise ValueError("الملف يجب أن يحتوي على 20 رسالة على الأقل وتشمل الفئتين Spam و Ham.")

    out["language"] = out["text"].apply(
        lambda t: "ar" if any("\u0600" <= ch <= "\u06FF" for ch in t) else "en"
    )
    out["id"] = range(1, len(out) + 1)
    return out[["id", "label", "language", "text"]]


class SpamDetectorEngine:
    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.dataset_summary: Dict[str, Any] = {}
        self.df: Optional[pd.DataFrame] = None

    def ensure_ready(self) -> None:
        if not os.path.exists(DATA_PATH):
            generate_dataset()
        self.df = pd.read_csv(DATA_PATH, encoding="utf-8")
        if os.path.exists(MODEL_ARTIFACT_PATH):
            try:
                bundle = joblib.load(MODEL_ARTIFACT_PATH)
                self.vectorizer = bundle["vectorizer"]
                self.models = bundle["models"]
                self.metrics = bundle["metrics"]
                self.dataset_summary = bundle["dataset_summary"]
                return
            except Exception:
                pass
        self.train_and_evaluate(self.df)

    def train_and_evaluate(
        self,
        df: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
        nb_alpha: float = 0.5,
        lr_c: float = 2.0,
        dataset_name: str = "Built-in Bilingual Spam/Ham Dataset",
    ) -> Dict[str, Any]:
        if df is None:
            if not os.path.exists(DATA_PATH):
                generate_dataset()
            df = pd.read_csv(DATA_PATH, encoding="utf-8")

        self.df = df.copy()
        cleaned_series = self.df["text"].apply(preprocess_text)
        y = (self.df["label"].str.lower() == "spam").astype(int).values

        X_train_text, X_test_text, y_train, y_test = train_test_split(
            cleaned_series.values,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=6000,
            sublinear_tf=True,
            min_df=2,
        )
        X_train = self.vectorizer.fit_transform(X_train_text)
        X_test = self.vectorizer.transform(X_test_text)
        X_all = self.vectorizer.transform(cleaned_series.values)

        nb_model = MultinomialNB(alpha=nb_alpha)
        nb_model.fit(X_train, y_train)

        lr_model = LogisticRegression(C=lr_c, max_iter=1000, random_state=42)
        lr_model.fit(X_train, y_train)

        self.models = {
            "naive_bayes": nb_model,
            "logistic_regression": lr_model,
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        feature_names = np.array(self.vectorizer.get_feature_names_out())

        model_specs = [
            ("naive_bayes", "Multinomial Naive Bayes", nb_model),
            ("logistic_regression", "Logistic Regression", lr_model),
        ]

        evaluated_metrics: Dict[str, Any] = {}
        for key, display_name, clf in model_specs:
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]
            cm = confusion_matrix(y_test, y_pred)
            cv_f1 = cross_val_score(clf, X_all, y, cv=cv, scoring="f1")

            top_spam, top_ham = self._extract_top_features(key, clf, feature_names)

            evaluated_metrics[key] = {
                "key": key,
                "name": display_name,
                "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)) * 100, 2),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)) * 100, 2),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)) * 100, 2),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)) * 100, 2),
                "cv_f1_mean": round(float(np.mean(cv_f1)) * 100, 2),
                "confusion_matrix": {
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                },
                "top_spam_features": top_spam,
                "top_ham_features": top_ham,
            }

        best_key = max(evaluated_metrics.keys(), key=lambda k: evaluated_metrics[k]["f1_score"])
        spam_count = int((self.df["label"] == "spam").sum())
        ham_count = int((self.df["label"] == "ham").sum())
        ar_count = int((self.df.get("language", pd.Series(dtype=str)) == "ar").sum())
        en_count = int(len(self.df) - ar_count)

        self.dataset_summary = {
            "dataset_name": dataset_name,
            "total_messages": int(len(self.df)),
            "spam_count": spam_count,
            "ham_count": ham_count,
            "spam_ratio": round(spam_count / len(self.df) * 100, 1),
            "ham_ratio": round(ham_count / len(self.df) * 100, 1),
            "arabic_count": ar_count,
            "english_count": en_count,
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "vocabulary_size": int(len(feature_names)),
            "best_model": best_key,
            "hyperparameters": {
                "test_split": round(test_size * 100),
                "nb_alpha": nb_alpha,
                "lr_c": lr_c,
            },
        }
        self.metrics = evaluated_metrics

        os.makedirs(os.path.dirname(MODEL_ARTIFACT_PATH), exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "models": self.models,
                "metrics": self.metrics,
                "dataset_summary": self.dataset_summary,
            },
            MODEL_ARTIFACT_PATH,
        )

        return self.get_dashboard_state()

    def _extract_top_features(
        self, key: str, clf: Any, feature_names: np.ndarray, top_n: int = 12
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if key == "logistic_regression":
            weights = clf.coef_[0]
        else:
            # Log-odds ratio between Spam (class 1) and Ham (class 0) in MultinomialNB
            weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

        top_spam_idx = np.argsort(weights)[-top_n:][::-1]
        top_ham_idx = np.argsort(weights)[:top_n]

        top_spam = [
            {"term": self._pretty_token(str(feature_names[i])), "weight": round(float(weights[i]), 3)}
            for i in top_spam_idx
        ]
        top_ham = [
            {"term": self._pretty_token(str(feature_names[i])), "weight": round(float(abs(weights[i])), 3)}
            for i in top_ham_idx
        ]
        return top_spam, top_ham

    @staticmethod
    def _pretty_token(term: str) -> str:
        replacements = {
            "urltoken": "<URL>",
            "emailtoken": "<EMAIL>",
            "currencytoken": "<MONEY/$>",
            "numtoken": "<NUMBER>",
            "multiexclaimtoken": "<!!>",
        }
        parts = [replacements.get(p, p) for p in term.split()]
        return " ".join(parts)

    def predict_email(self, text: str, selected_model: str = "both") -> Dict[str, Any]:
        if self.vectorizer is None or not self.models:
            self.ensure_ready()

        prep = preprocess_with_details(text)
        X_vec = self.vectorizer.transform([prep["cleaned_text"]])
        feature_names = np.array(self.vectorizer.get_feature_names_out())

        predictions: Dict[str, Any] = {}
        for key, clf in self.models.items():
            probs = clf.predict_proba(X_vec)[0]
            ham_prob = float(probs[0])
            spam_prob = float(probs[1])
            label = "spam" if spam_prob >= 0.5 else "ham"

            contributions = self._explain_instance(key, clf, X_vec, feature_names)

            predictions[key] = {
                "model_key": key,
                "model_name": self.metrics[key]["name"],
                "label": label,
                "label_ar": "رسالة مزعجة (Spam)" if label == "spam" else "رسالة طبيعية (Ham)",
                "spam_probability": round(spam_prob * 100, 2),
                "ham_probability": round(ham_prob * 100, 2),
                "confidence": round(max(spam_prob, ham_prob) * 100, 2),
                "top_contributors": contributions,
            }

        primary_key = (
            selected_model
            if selected_model in predictions
            else self.dataset_summary.get("best_model", "logistic_regression")
        )

        return {
            "primary_model": primary_key,
            "primary_result": predictions[primary_key],
            "all_models": predictions,
            "preprocessing": prep,
        }

    def _explain_instance(
        self, key: str, clf: Any, X_vec: Any, feature_names: np.ndarray
    ) -> List[Dict[str, Any]]:
        nonzero_indices = X_vec.nonzero()[1]
        if len(nonzero_indices) == 0:
            return []

        if key == "logistic_regression":
            weights = clf.coef_[0]
        else:
            weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

        items = []
        for idx in nonzero_indices:
            tfidf_val = float(X_vec[0, idx])
            score = tfidf_val * float(weights[idx])
            raw_term = str(feature_names[idx])
            items.append(
                {
                    "raw_term": raw_term,
                    "term": self._pretty_token(raw_term),
                    "direction": "spam" if score > 0 else "ham",
                    "impact": round(abs(score), 3),
                    "signed_score": round(score, 3),
                }
            )

        items.sort(key=lambda x: x["impact"], reverse=True)
        return items[:10]

    def get_samples(
        self, label_filter: str = "all", lang_filter: str = "all", search: str = "", limit: int = 30
    ) -> List[Dict[str, Any]]:
        if self.df is None:
            self.ensure_ready()
        sub = self.df.copy()
        if label_filter in ("spam", "ham"):
            sub = sub[sub["label"] == label_filter]
        if lang_filter in ("ar", "en") and "language" in sub.columns:
            sub = sub[sub["language"] == lang_filter]
        if search.strip():
            q = search.strip().lower()
            sub = sub[sub["text"].str.lower().str.contains(q, regex=False, na=False)]
        return sub.head(limit).to_dict(orient="records")

    def get_dashboard_state(self) -> Dict[str, Any]:
        if self.vectorizer is None or not self.models:
            self.ensure_ready()
        return {
            "dataset": self.dataset_summary,
            "models": self.metrics,
        }
