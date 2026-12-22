# 🏭 Smart Machine Failure Prediction System

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-AI4I%202020%20UCI-success.svg)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

A software-only Machine Learning classification system designed to estimate equipment failure risk from machine operating parameters. Built using the **UCI AI4I 2020 Predictive Maintenance Dataset**—a synthetic industrial predictive maintenance dataset designed to simulate real-world machine operating conditions—the system uses a **Random Forest Classifier** with domain-inspired feature engineering and is served through an interactive **Streamlit** web application.

---

## 📌 Table of Contents

 1. [Project Overview & Objectives](#-project-overview--objectives)
 2. [Dataset Description & Anti-Leakage Protocol](#-dataset-description--anti-leakage-protocol)
 3. [Machine Learning Pipeline Architecture](#-machine-learning-pipeline-architecture)
 4. [Actual Model Evaluation Results](#-actual-model-evaluation-results)
 5. [Project Structure](#-project-structure)
 6. [Installation & Setup](#-installation--setup)
 7. [Running the Application](#-running-the-application)
 8. [Automated Testing](#-automated-testing)
 9. [Operational Scenarios & Physics Verification](#-operational-scenarios--physics-verification)
10. [System Limitations](#-system-limitations)

---

## 🎯 Project Overview & Objectives

In industrial manufacturing, unexpected machine breakdowns disrupt production schedules, increase maintenance expenses, and create safety hazards.

This software-only project implements an end-to-end classification pipeline and interactive web interface that accepts manually entered operating parameters (not live factory hardware or physical sensors):

- Ambient Air Temperature ($K$ and $^\circ C$)
- Internal Process Temperature ($K$ and $^\circ C$)
- Spindle Rotational Speed ($rpm$)
- Applied Torque ($Nm$)
- Cumulative Tool Wear ($min$)
- Product Quality Variant ($L$, $M$, $H$)

### Maintenance Strategy Paradigm

- **Reactive Maintenance (Run-to-failure):** Repairs occur only after breakdown, causing unplanned stoppages and emergency repair costs.
- **Preventive Maintenance (Calendar-based):** Components are replaced at fixed time intervals regardless of operating condition.
- **Predictive Maintenance (Model-based - Our Solution):** Supplied operating parameters are evaluated by a trained classification model to estimate failure risk and help prioritize maintenance reviews.

---

## 📊 Dataset Description & Anti-Leakage Protocol

### Dataset: AI4I 2020 Predictive Maintenance Dataset

- **Source:** UCI Machine Learning Repository (10,000 simulated records).
- **Nature of Data:** Synthetic industrial predictive maintenance dataset designed to simulate real-world machine operating conditions (not live measurements collected directly from physical factory machines).
- **Target Variable:** `Machine failure` (binary: 0 = Normal, 1 = Failure).
- **Class Distribution:** Severe class imbalance:
  - **Normal Class (0):** 9,661 samples (**96.61%**)
  - **Failure Class (1):** 339 samples (**3.39%**)

### Features & Feature Roles

| Column Name | Type | Physical Meaning | Pipeline Role |
| :--- | :---: | :--- | :--- |
| `UDI` | Integer | Row record index (1 to 10,000) | **Excluded** (Arbitrary ID) |
| `Product ID` | String | Variant tracking serial (e.g., `L47181`) | **Excluded** (Redundant with Type) |
| `Type` | Categorical | Product quality variant: L (60%), M (30%), H (10%) | **Input Feature** (One-Hot Encoded) |
| `Air temperature [K]` | Float | Ambient environment air temperature (295.3 - 304.5 K) | **Input Feature** |
| `Process temperature [K]` | Float | Internal machining operation temperature (305.7 - 313.8 K) | **Input Feature** |
| `Rotational speed [rpm]` | Integer | Spindle rotational velocity (1168 - 2886 rpm) | **Input Feature** |
| `Torque [Nm]` | Float | Output spindle torque (3.8 - 76.6 Nm) | **Input Feature** |
| `Tool wear [min]` | Integer | Cumulative tool cut time (0 - 253 min) | **Input Feature** |
| `Machine failure` | Binary | 0 = Normal operation, 1 = Failure | **Target Variable (**$y$**)** |
| `TWF, HDF, PWF, OSF, RNF` | Binary | Specific post-failure breakdown diagnosis labels | **EXCLUDED (Anti-Leakage Guard)** |

> [!IMPORTANT]
> **Anti-Leakage Protocol:** The dataset includes post-hoc failure mode diagnosis indicators (`TWF`: Tool Wear Failure, `HDF`: Heat Dissipation Failure, `PWF`: Power Failure, `OSF`: Overstrain Failure, `RNF`: Random Failure). These columns describe *why* an event failed after inspection. Feeding them into the classifier would constitute **Data Leakage**. All failure-mode columns and arbitrary serial numbers are strictly excluded from model inputs.

---

## ⚙️ Machine Learning Pipeline Architecture

### 1. Domain Feature Engineering

In addition to raw inputs, a custom Scikit-learn transformer (`FeatureEngineer`) derives three domain features:

1. **Temperature Differential ($\Delta T$):**
   $$\Delta T = \text{Process Temperature [K]} - \text{Air Temperature [K]}$$
   Related to the dataset's Heat Dissipation Failure (HDF) rule.
2. **Mechanical Power Proxy (Internal Pipeline Feature):**
   $$\text{Power\_proxy} = \text{Torque [Nm]} \times \text{Rotational Speed [rpm]}$$
   Proportional to true mechanical power in Watts ($P = \tau \times \omega = \text{Torque} \times \text{Speed} \times \frac{2\pi}{60}$), which is computed and displayed in Watts and kilowatts inside the web interface.
3. **Cumulative Overstrain Proxy:**
   $$\text{Overstrain} = \text{Tool Wear [min]} \times \text{Torque [Nm]}$$
   Measures cumulative tool wear-torque stress relative to the dataset's variant limits.

### 2. Stratified Data Splitting

- **80% Training Set:** 8,000 samples (271 failure events = 3.39%).
- **20% Test Set:** 2,000 unseen samples (68 failure events = 3.40%).
- **Stratification:** Guarantees identical rare event representation across train and test partitions.

### 3. Classification Algorithm & Imbalance Mitigation

- **Algorithm:** `RandomForestClassifier` (100 decision trees).
- **Class Balancing:** `class_weight='balanced'` assigns penalty weights inversely proportional to class frequencies, preventing majority class bias and maximizing recall on rare failure events.

---

## 📈 Actual Model Evaluation Results

All performance figures below are computed on **2,000 unseen stratified test samples** (not training data):

```text
=============================================
           ACTUAL MODEL RESULTS
=============================================
 Accuracy:           99.25%
 Precision:          93.44%
 Recall:             83.82%
 F1-Score:           88.37%
 ROC-AUC Score:      96.59%
 Average Precision:  85.87%
---------------------------------------------
Confusion Matrix Breakdown:
 - True Negatives (TN):  1,928 (Correctly identified Normal)
 - False Positives (FP): 4 (False alarms; 0.2% rate)
 - False Negatives (FN): 11 (Missed failures)
 - True Positives (TP):  57 (Correctly detected Failures)
=============================================
```

### Feature Importance Rankings

1. **Rotational speed \[rpm\]:** 20.24%
2. **Mechanical Power:** 18.24%
3. **Torque \[Nm\]:** 18.23%
4. **Tool wear \[min\]:** 13.71%
5. **Overstrain:** 12.32%
6. **Temperature Differential ($\Delta T$):** 9.34%
7. **Air temperature \[K\]:** 4.52%
8. **Process temperature \[K\]:** 2.58%
9. **Type_M / Type_L:** 0.83%

---

## 🔬 Illustrative Scenarios & Dataset Rules

The application includes four illustrative operating scenarios based on the synthetic generation rules of the UCI AI4I 2020 dataset. These thresholds are illustrative dataset rules rather than validated industrial standards, and the Random Forest model predicts overall binary failure probability (`Machine failure`) rather than diagnosing exact root causes:

| Scenario | Illustrative Parameter Pattern | Model Prediction | Estimated Failure Risk | Dataset Rule Context |
| :--- | :--- | :---: | :---: | :--- |
| **1. Normal Operation** | $\Delta T = 10.5\text{ K}$, $P = 6,817\text{ W}$, Wear×Torque = $420$ | **Normal (0)** | **1.0%** | Outside the synthetic dataset's failure-rule thresholds. |
| **2. Heat Dissipation Risk (HDF)** | $\Delta T = 8.2\text{ K} < 8.6\text{ K}$, Speed = $1,320\text{ rpm} < 1,380\text{ rpm}$ | **Failure (1)** | **95.0%** | Matches the dataset's synthetic HDF rule ($\Delta T < 8.6\text{ K}$ and speed $< 1,380\text{ rpm}$). |
| **3. Power Overload Risk (PWF)** | $P = 9,651\text{ W} > 9,000\text{ W}$ | **Failure (1)** | **97.0%** | Calculated mechanical power ($P = \tau \times \omega$) exceeds the dataset's $9,000\text{ W}$ rule ceiling. |
| **4. Overstrain Risk (OSF)** | Wear×Torque = $13,330 > 11,000\text{ min}\cdot\text{Nm}$ (Type L) | **Failure (1)** | **99.0%** | Wear × Torque exceeds the dataset's $11,000\text{ min}\cdot\text{Nm}$ rule threshold for Variant L. |

---

## 📁 Project Structure

```text
Predictive_Maintenance_Final_Submission/
│
├── .streamlit/
│   └── config.toml                 # Light theme & UI configuration
│
├── data/
│   └── ai4i2020.csv                # UCI AI4I 2020 synthetic dataset (10,000 records)
│
├── model/
│   ├── predictive_maintenance_model.joblib  # Trained model & preprocessing pipeline (scikit-learn 1.9.1)
│   ├── model_metrics.json          # Quantitative evaluation results
│   ├── feature_importance.json     # Feature importance rankings
│   ├── confusion_matrix.png        # Confusion matrix visual plot
│   ├── feature_importance.png      # Feature importance bar plot
│   ├── roc_curve.png               # ROC curve plot
│   └── precision_recall_curve.png  # Precision-Recall curve plot
│
├── notebooks/
│   └── exploratory_data_analysis_and_model.ipynb  # Exploratory analysis and training notebook
│
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── data_loader.py              # Data loading & anti-leakage column filtering
│   ├── features.py                 # FeatureEngineer domain transformer
│   └── model_utils.py              # Pipeline construction, evaluation & serialization
│
├── tests/
│   └── test_pipeline.py            # Automated test suite
│
├── app.py                          # Streamlit web application
├── train.py                        # Standalone reproducible training pipeline
├── requirements.txt                # Pinned/compatible Python dependencies
└── README.md                       # Project documentation
```

---

## 💻 Installation & Setup

### 1. Prerequisites

- Python 3.11, 3.12, or 3.13 installed (compatible with `scikit-learn==1.9.1`).

### 2. Navigate to Project Directory

```bash
cd Predictive_Maintenance_Final_Submission
```

### 3. Create and Activate Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows (PowerShell):
venv\Scripts\Activate.ps1

# Linux / macOS:
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

Launch the Streamlit web dashboard:

```bash
streamlit run app.py
```

The interface will automatically open at `http://localhost:8501`.

The application includes four sections:

1. **Overview:** Project problem statement, maintenance strategies, and system architecture.
2. **Failure Prediction:** Interactive manual parameter entry, sample machine scenarios, estimated failure risk bar, and illustrative dataset rule indicators.
3. **Machine Dashboard:** Product variant failure rate comparisons, torque-speed scatter plot, and parameter statistics.
4. **Model Performance:** Test-set evaluation metrics, confusion matrix breakdown, feature importances, ROC curve, and Precision-Recall curve.

---

## 🧪 Automated Testing

Execute the automated test suite covering data integrity, anti-leakage guards, physics transformations, and all four operational scenarios:

```bash
python -m unittest discover -s tests -v
```

Expected output:

```text
test_01_dataset_exists_and_valid ... ok
test_02_data_leakage_prevention ... ok
test_03_feature_engineer_transformer ... ok
test_04_scenario_normal_operation ... ok
test_05_scenario_heat_dissipation_failure ... ok
test_06_scenario_power_failure_overload ... ok
test_07_scenario_overstrain_failure ... ok
test_08_model_metrics_file ... ok
test_09_model_loads_without_version_warning ... ok
----------------------------------------------------------------------
Ran 9 tests 

OK
```

---

## 🔄 Retraining the Model (Optional)

The trained model is already persisted in `model/predictive_maintenance_model.joblib`. To retrain from scratch, recompute metrics, and regenerate all evaluation plots:

```bash
python train.py
```

---

## ⚠️ System Limitations

1. **Synthetic Dataset:** The UCI AI4I 2020 dataset is a synthetic predictive maintenance dataset designed to simulate industrial operating conditions rather than actual live measurements collected from factory equipment.
2. **Manual Inputs Only (No Live Sensors):** The Streamlit interface evaluates manually entered operating parameters using a saved model and is not connected to physical machines or real-time sensor streams.
3. **Estimated Risk Only (No Root-Cause Guarantee):** The model estimates binary failure probability (`Machine failure`) and does not guarantee whether a machine will fail or isolate exact root-cause failure modes (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
4. **Unobserved Factors & Random Failures (`RNF`):** Failures caused by unmonitored external factors or purely stochastic events (`RNF`: 19 cases in the dataset) cannot be reliably anticipated from the six input parameters alone.
5. **Educational / Advisory Purpose:** This project is an academic decision-support demonstration and is not intended to replace certified mechanical engineering inspections or safety-critical controls.

---

## 📜 License

This project is open-source under the MIT License and prepared for academic submission and evaluation.