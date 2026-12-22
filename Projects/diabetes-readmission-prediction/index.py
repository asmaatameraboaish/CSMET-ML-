import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# 1. Load Dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
]
df = pd.read_csv(url, names=column_names)

# 2. Replace Invalid Zeros with NaN & Record Missingness Flags
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in ['Insulin', 'SkinThickness']:
    df[f'{col}_missing'] = (df[col] == 0).astype(int)

df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

# 3. Domain Feature Engineering
df['Glucose_BMI_ratio'] = df['Glucose'] / (df['BMI'] + 1e-5)
df['Glucose_Age_product'] = df['Glucose'] * df['Age']
df['Metabolic_index'] = (df['Glucose'] * df['BMI'] * df['Age']) / 1000.0

# 4. Split Features (X) & Target (y)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 5. Stratified Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Impute Missing Values with Median (Fit on Train Only)
imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 7. Tune Random Forest & Gradient Boosting
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid={
        'n_estimators': [200, 300],
        'max_depth': [5, 7, 10],
        'min_samples_split': [5, 10],
        'class_weight': ['balanced', None],
    },
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1,
)
rf_grid.fit(X_train_imp, y_train)

gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid={
        'n_estimators': [100, 150],
        'learning_rate': [0.03, 0.05, 0.1],
        'max_depth': [2, 3, 4],
        'subsample': [0.8, 1.0],
    },
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1,
)
gb_grid.fit(X_train_imp, y_train)

# Pick whichever model achieves higher CV ROC-AUC
if gb_grid.best_score_ > rf_grid.best_score_:
    best_model = gb_grid.best_estimator_
    model_name = f"GradientBoosting ({gb_grid.best_params_})"
else:
    best_model = rf_grid.best_estimator_
    model_name = f"RandomForest ({rf_grid.best_params_})"

# 8. Optimize Decision Threshold on Out-of-Fold Training Probabilities
oof_probs = cross_val_predict(best_model, X_train_imp, y_train, cv=cv, method='predict_proba')[:, 1]
thresholds = np.linspace(0.25, 0.75, 101)
best_thresh = max(thresholds, key=lambda t: accuracy_score(y_train, (oof_probs >= t).astype(int)))

# 9. Evaluate on Held-Out Test Set
y_prob = best_model.predict_proba(X_test_imp)[:, 1]
y_pred = (y_prob >= best_thresh).astype(int)

print("Selected Model:", model_name)
print(f"Tuned Threshold: {best_thresh:.3f}")
print("\n--- Model Performance Report ---")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# ==========================================
# VISUALIZATIONS USING MATPLOTLIB & SEABORN
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False)
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')
axes[0].set_xticklabels(['No Readmit', 'Readmit'])
axes[0].set_yticklabels(['No Readmit', 'Readmit'])

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)
axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_val:.2f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('Receiver Operating Characteristic (ROC)')
axes[1].legend(loc="lower right")

# Feature Importance
feature_importances = pd.Series(best_model.feature_importances_, index=X.columns)
feature_importances.nlargest(5).plot(kind='barh', ax=axes[2], color='teal')
axes[2].set_title('Top 5 Important Features')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.show()
