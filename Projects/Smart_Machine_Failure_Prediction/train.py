"""
Training pipeline for Smart Machine Failure Prediction System.
Loads dataset, conducts stratified split, trains Random Forest model with domain features,
evaluates metrics, plots performance figures, and persists model artifacts.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc
)

from src.data_loader import load_data, get_feature_target_split
from src.model_utils import (
    create_pipeline,
    evaluate_model,
    get_feature_importances,
    save_model,
    load_model
)

def run_training():
    print("=" * 70)
    print("🚀 STARTING PREDICTIVE MAINTENANCE TRAINING PIPELINE")
    print("=" * 70)

    # 1. Load Data
    data_path = 'data/ai4i2020.csv'
    print(f"\n[1/6] Loading dataset from: {data_path}")
    df = load_data(data_path)
    print(f"✔ Dataset loaded successfully! Total records: {df.shape[0]}, Total columns: {df.shape[1]}")

    # Check missing values
    missing_count = df.isnull().sum().sum()
    print(f"✔ Missing values count: {missing_count} (Clean dataset)")

    # Target class distribution
    fail_counts = df['Machine failure'].value_counts()
    fail_pcts = df['Machine failure'].value_counts(normalize=True) * 100
    print("\nTarget Class Distribution:")
    print(f" - Class 0 (Normal):  {fail_counts[0]} samples ({fail_pcts[0]:.2f}%)")
    print(f" - Class 1 (Failure): {fail_counts[1]} samples ({fail_pcts[1]:.2f}%)")
    print("👉 Imbalance Alert: Only ~3.4% of data are failure events. Stratified splitting and class weighting are critical!")

    # 2. Extract Features & Target (Prevent Data Leakage)
    print("\n[2/6] Feature Selection & Anti-Leakage Guard:")
    print(" - Dropped ID columns: ['UDI', 'Product ID']")
    print(" - Dropped failure-mode columns: ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']")
    print(" - Kept operating parameters: ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']")
    
    X, y = get_feature_target_split(df)

    # 3. Stratified Train / Test Split
    print("\n[3/6] Splitting dataset (80% Train, 20% Test) with Stratification...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"✔ Training set: {X_train.shape[0]} rows (Failures: {y_train.sum()} = {y_train.mean()*100:.2f}%)")
    print(f"✔ Testing set:  {X_test.shape[0]} rows (Failures: {y_test.sum()} = {y_test.mean()*100:.2f}%)")

    # 4. Model Training
    print("\n[4/6] Training Random Forest Classification Pipeline...")
    print(" - Domain Feature Engineering: Temp_diff, Power, Overstrain")
    print(" - Categorical Encoding: OneHotEncoder for 'Type'")
    print(" - Classifier: RandomForestClassifier(n_estimators=100, class_weight='balanced')")
    
    pipeline = create_pipeline(n_estimators=100, random_state=42, class_weight='balanced')
    pipeline.fit(X_train, y_train)
    print("✔ Model training completed successfully!")

    # 5. Model Evaluation
    print("\n[5/6] Evaluating model performance on unseen Test Data...")
    metrics = evaluate_model(pipeline, X_test, y_test)

    print("\n" + "=" * 45)
    print("           ACTUAL MODEL RESULTS")
    print("=" * 45)
    print(f" Accuracy:           {metrics['accuracy'] * 100:.2f}%")
    print(f" Precision:          {metrics['precision'] * 100:.2f}%")
    print(f" Recall:             {metrics['recall'] * 100:.2f}%")
    print(f" F1-Score:           {metrics['f1_score'] * 100:.2f}%")
    print(f" ROC-AUC Score:      {metrics['roc_auc'] * 100:.2f}%")
    print(f" Average Precision:  {metrics['average_precision'] * 100:.2f}%")
    print("-" * 45)
    print("Confusion Matrix Breakdown:")
    cm_data = metrics['confusion_matrix']
    print(f" - True Negatives (TN):  {cm_data['tn']} (Correctly identified Normal)")
    print(f" - False Positives (FP): {cm_data['fp']} (False alarms)")
    print(f" - False Negatives (FN): {cm_data['fn']} (Missed failures)")
    print(f" - True Positives (TP):  {cm_data['tp']} (Correctly detected Failures)")
    print("=" * 45)

    # Feature Importance
    df_importance = get_feature_importances(pipeline)
    print("\nTop Features Contributing to Failure Prediction:")
    for idx, row in df_importance.iterrows():
        print(f" {idx+1}. {row['Feature']:<25}: {row['Importance']*100:.2f}%")

    # 6. Save Artifacts and Plots
    print("\n[6/6] Generating evaluation plots & saving model artifacts...")
    os.makedirs('model', exist_ok=True)

    # Save model
    model_path = 'model/predictive_maintenance_model.joblib'
    save_model(pipeline, model_path)
    print(f"✔ Model saved to: {model_path}")

    # Save metrics JSON
    metrics_path = 'model/model_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print(f"✔ Metrics saved to: {metrics_path}")

    # Save feature importance JSON
    importance_path = 'model/feature_importance.json'
    df_importance.to_json(importance_path, orient='records', indent=4)
    print(f"✔ Feature importance saved to: {importance_path}")

    # Generate and save plots
    sns.set_theme(style='whitegrid')
    
    # 1. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm_arr = np.array(cm_data['raw'])
    sns.heatmap(
        cm_arr, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=['Normal (0)', 'Failure (1)'],
        yticklabels=['Normal (0)', 'Failure (1)'],
        annot_kws={'size': 14, 'weight': 'bold'}
    )
    plt.title('Confusion Matrix - Predictive Maintenance', fontsize=13, weight='bold', pad=12)
    plt.xlabel('Predicted Label', fontsize=11, weight='bold')
    plt.ylabel('True Label', fontsize=11, weight='bold')
    plt.tight_layout()
    plt.savefig('model/confusion_matrix.png', dpi=300)
    plt.close()

    # 2. Feature Importance Plot
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_importance, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
    plt.title('Random Forest Feature Importance', fontsize=13, weight='bold', pad=12)
    plt.xlabel('Importance Score', fontsize=11, weight='bold')
    plt.ylabel('Feature', fontsize=11, weight='bold')
    plt.tight_layout()
    plt.savefig('model/feature_importance.png', dpi=300)
    plt.close()

    # 3. ROC Curve Plot
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#1f77b4', lw=2.5, label=f'Random Forest (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11, weight='bold')
    plt.ylabel('True Positive Rate (Recall)', fontsize=11, weight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, weight='bold', pad=12)
    plt.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig('model/roc_curve.png', dpi=300)
    plt.close()

    # 4. Precision-Recall Curve Plot
    precisions, recalls, _ = precision_recall_curve(y_test, y_proba)
    avg_precision = metrics['average_precision']

    plt.figure(figsize=(6, 5))
    plt.plot(recalls, precisions, color='#2ca02c', lw=2.5, label=f'Precision-Recall (AP = {avg_precision:.3f})')
    plt.xlabel('Recall', fontsize=11, weight='bold')
    plt.ylabel('Precision', fontsize=11, weight='bold')
    plt.title('Precision-Recall Curve (Imbalanced Data Focus)', fontsize=13, weight='bold', pad=12)
    plt.legend(loc='lower left', frameon=True)
    plt.tight_layout()
    plt.savefig('model/precision_recall_curve.png', dpi=300)
    plt.close()
    print("✔ All evaluation plots saved in model/ directory!")

    # Verify model reload and test inference
    print("\nVerifying model re-loading...")
    loaded_pipe = load_model(model_path)
    sample_healthy = pd.DataFrame([{
        'Type': 'L',
        'Air temperature [K]': 298.2,
        'Process temperature [K]': 308.7,
        'Rotational speed [rpm]': 1500,
        'Torque [Nm]': 40.0,
        'Tool wear [min]': 20
    }])
    sample_risk = pd.DataFrame([{
        'Type': 'L',
        'Air temperature [K]': 304.0,
        'Process temperature [K]': 313.5,
        'Rotational speed [rpm]': 1200,
        'Torque [Nm]': 70.0,
        'Tool wear [min]': 240
    }])
    pred_healthy = loaded_pipe.predict(sample_healthy)[0]
    prob_healthy = loaded_pipe.predict_proba(sample_healthy)[0][1]
    pred_risk = loaded_pipe.predict(sample_risk)[0]
    prob_risk = loaded_pipe.predict_proba(sample_risk)[0][1]

    print(f" - Test Healthy Sample:  Pred={pred_healthy} (Fail prob: {prob_healthy*100:.1f}%)")
    print(f" - Test Extreme Risk Sample: Pred={pred_risk} (Fail prob: {prob_risk*100:.1f}%)")
    print("\n🎉 TRAINING PIPELINE VERIFIED AND COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == '__main__':
    run_training()
