"""
Model utility module: Pipeline building, evaluation, plotting, and persistence.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from src.features import FeatureEngineer

def create_pipeline(n_estimators: int = 100, random_state: int = 42, class_weight: str = 'balanced') -> Pipeline:
    """
    Build complete scikit-learn Pipeline incorporating:
    1. Feature engineering (Temp_diff, Power, Overstrain)
    2. Column preprocessing (OneHotEncoder for categorical 'Type', passthrough for numeric)
    3. Random Forest Classifier
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), ['Type'])
        ],
        remainder='passthrough'
    )

    rf_classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ('feature_engineer', FeatureEngineer()),
        ('preprocessor', preprocessor),
        ('classifier', rf_classifier)
    ])

    return pipeline

def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Compute comprehensive metrics on test data:
    Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision, Confusion Matrix.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_proba)),
        'average_precision': float(average_precision_score(y_test, y_proba)),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp),
            'raw': cm.tolist()
        },
        'test_counts': {
            'total': int(len(y_test)),
            'normal': int((y_test == 0).sum()),
            'failures': int((y_test == 1).sum())
        },
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }

    return metrics

def get_feature_importances(model: Pipeline) -> pd.DataFrame:
    """
    Extract feature importances from trained pipeline with readable feature names.
    """
    rf = model.named_steps['classifier']
    preprocessor = model.named_steps['preprocessor']

    # Get feature names after feature_engineer:
    # ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 'Temp_diff', 'Power', 'Overstrain']
    # Type is one-hot encoded: Type_L, Type_M (with drop='first' -> depending on categories, e.g. 'Type_M', 'Type_L' if 'H' was first)
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(['Type']).tolist()
    
    # Numeric features that pass through
    numeric_features = [
        'Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]',
        'Temp_diff',
        'Power',
        'Overstrain'
    ]
    all_feature_names = cat_feature_names + numeric_features

    importances = rf.feature_importances_
    df_importance = pd.DataFrame({
        'Feature': all_feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)

    return df_importance

def save_model(model: Pipeline, file_path: str = 'model/predictive_maintenance_model.joblib'):
    """Save trained pipeline with joblib."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)

def load_model(file_path: str = 'model/predictive_maintenance_model.joblib') -> Pipeline:
    """Load trained pipeline from disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found at '{file_path}'. Please run training script first.")
    return joblib.load(file_path)
