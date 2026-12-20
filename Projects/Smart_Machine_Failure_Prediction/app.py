"""
Smart Machine Failure Prediction System
Production Streamlit Web Application
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Ensure custom transformers are accessible
from src.features import FeatureEngineer

# Page Configuration
st.set_page_config(
    page_title="Smart Machine Failure Prediction System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Industrial Modern Dashboard Styling (Light Theme Focused)
st.markdown("""
<style>
    /* Hide Streamlit default chrome safely */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: visible;}
    .stDeployButton {display: none;}

    /* Base application background */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header card */
    .header-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
        color: #ffffff;
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }
    
    .header-box h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
    }
    
    .header-box p {
        margin: 8px 0 0 0;
        font-size: 1.05rem;
        color: #e2e8f0;
    }

    /* KPI Metrics Cards */
    .metric-card {
        background: #ffffff;
        padding: 18px 22px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #0284c7;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        margin-bottom: 15px;
    }
    
    .metric-title {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 4px;
    }
    
    .metric-sub {
        font-size: 0.85rem;
        color: #059669;
        font-weight: 500;
        margin-top: 4px;
    }

    /* Prediction Result Cards */
    .result-normal {
        background: #f0fdf4;
        border: 2px solid #22c55e;
        border-radius: 12px;
        padding: 24px;
        color: #14532d;
        margin-top: 20px;
        box-shadow: 0 2px 8px rgba(34, 197, 94, 0.08);
    }

    .result-danger {
        background: #fef2f2;
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 24px;
        color: #7f1d1d;
        margin-top: 20px;
        box-shadow: 0 2px 8px rgba(239, 68, 68, 0.08);
    }

    /* Info card */
    .info-card {
        background: #ffffff;
        padding: 22px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        margin-bottom: 20px;
        color: #1e293b;
    }

    .info-card h4 {
        color: #0f172a;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 12px;
    }

    .info-card ul {
        margin: 0;
        padding-left: 20px;
        color: #334155;
    }

    .info-card li {
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Cache Model and Data Loading
@st.cache_resource
def load_trained_model():
    model_path = os.path.join("model", "predictive_maintenance_model.joblib")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

@st.cache_data
def load_metrics():
    metrics_path = os.path.join("model", "model_metrics.json")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_feature_importance():
    imp_path = os.path.join("model", "feature_importance.json")
    if not os.path.exists(imp_path):
        return None
    return pd.read_json(imp_path)

@st.cache_data
def load_dataset():
    data_path = os.path.join("data", "ai4i2020.csv")
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)

# Load artifacts
model = load_trained_model()
metrics = load_metrics()
df_importance = load_feature_importance()
df_raw = load_dataset()

# Sidebar Navigation (4 core sections)
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/maintenance.png", width=64)
    st.title("Navigation")
    st.caption("AI Predictive Maintenance System")
    
    page = st.radio(
        "Select Module:",
        [
            "Overview",
            "Failure Prediction",
            "Machine Dashboard",
            "Model Performance"
        ]
    )

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================
if page == "Overview":
    st.markdown("""
    <div class="header-box">
        <h1>Smart Machine Failure Prediction System</h1>
        <p>Machine Learning Failure Risk Estimation Using Operating Parameters</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("""
        ### Problem Statement
        In industrial manufacturing, unexpected machine breakdowns can disrupt production schedules, 
        increase maintenance costs, and introduce operational hazards. 
        
        **Predictive Maintenance** applies machine learning to operating parameters 
        (ambient and process temperatures, spindle rotational speed, torque, and tool wear) 
        to estimate the probability of machine failure before maintenance intervals are missed.
        
        ### Maintenance Approaches
        - **Reactive Maintenance (Run-to-failure):** Equipment is repaired only after breaking down, leading to unplanned downtime.
        - **Preventive Maintenance (Time-based):** Parts are replaced on fixed schedules regardless of operating condition.
        - **Predictive Maintenance (Model-based - Our Approach):** Operating parameters entered by the user are evaluated by a classification model to estimate failure risk and help prioritize inspections.
        
        ### Architecture & Implementation
        - **Core Model:** Random Forest Classifier trained with stratified splitting and balanced class weighting (`class_weight='balanced'`).
        - **Feature Engineering:** Domain-inspired derived parameters (temperature difference, mechanical power proxy, and wear-torque product).
        - **Leakage Prevention:** Specific failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and identifiers (`UDI`, `Product ID`) are excluded from training.
        - **Data Source:** UCI AI4I 2020 Predictive Maintenance Dataset (a synthetic industrial predictive maintenance dataset designed to simulate real-world machine operating conditions).
        - **Input Mode:** Manual parameter entry using a saved model (not connected to live sensors or factory hardware).
        """)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>Dataset & Model Highlights</h4>
            <ul>
                <li><strong>Dataset Size:</strong> 10,000 simulated records (synthetic industrial data)</li>
                <li><strong>Target Variable:</strong> Machine failure (0 = Normal, 1 = Failure)</li>
                <li><strong>Class Balance:</strong> 96.61% Normal vs 3.39% Failure (imbalanced)</li>
                <li><strong>Model Accuracy:</strong> 99.25% on held-out test split</li>
                <li><strong>Failure Recall:</strong> 83.82% (57 of 68 test failure cases)</li>
                <li><strong>Precision:</strong> 93.44% (low false positive rate on test set)</li>
                <li><strong>ROC-AUC:</strong> 96.59% on held-out test split</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# PAGE 2: FAILURE PREDICTION
# ==========================================
elif page == "Failure Prediction":
    st.markdown("""
    <div class="header-box">
        <h1>Interactive Machine Failure Prediction</h1>
        <p>Enter machine operating parameters manually to estimate failure risk using the trained model.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if model is None:
        st.error("The trained model artifact `model/predictive_maintenance_model.joblib` was not found. Please run `python train.py` first.")
        st.stop()

    # Sample Machine Scenarios
    st.markdown("### Sample Machine Scenarios")
    st.caption("Select an illustrative operating scenario based on AI4I 2020 dataset patterns to populate the input fields:")
    preset_cols = st.columns(4)
    
    # Initialize session state for inputs
    if "input_type" not in st.session_state:
        st.session_state.input_type = "M"
        st.session_state.input_air_temp = 298.1
        st.session_state.input_proc_temp = 308.6
        st.session_state.input_speed = 1550
        st.session_state.input_torque = 42.0
        st.session_state.input_wear = 10

    # Scenario 1: Normal Operation
    if preset_cols[0].button("🟢 Normal Operation", use_container_width=True):
        st.session_state.input_type = "M"
        st.session_state.input_air_temp = 298.1
        st.session_state.input_proc_temp = 308.6
        st.session_state.input_speed = 1550
        st.session_state.input_torque = 42.0
        st.session_state.input_wear = 10

    # Scenario 2: Heat Dissipation Failure (HDF)
    # Physically verified: ΔT < 8.6 K and Speed < 1380 rpm
    if preset_cols[1].button("🔴 Heat Dissipation Risk", use_container_width=True):
        st.session_state.input_type = "L"
        st.session_state.input_air_temp = 302.3
        st.session_state.input_proc_temp = 310.5
        st.session_state.input_speed = 1320
        st.session_state.input_torque = 48.0
        st.session_state.input_wear = 120

    # Scenario 3: Power Overload Failure (PWF)
    # Physically verified: Power > 9000 W (P = Torque * Speed * 2*pi/60)
    if preset_cols[2].button("🔴 Power Overload Risk", use_container_width=True):
        st.session_state.input_type = "L"
        st.session_state.input_air_temp = 298.4
        st.session_state.input_proc_temp = 308.2
        st.session_state.input_speed = 1280
        st.session_state.input_torque = 72.0
        st.session_state.input_wear = 50

    # Scenario 4: Overstrain Failure (OSF)
    # Physically verified: Tool wear * Torque > 11,000 for Type L
    if preset_cols[3].button("🔴 Overstrain Risk", use_container_width=True):
        st.session_state.input_type = "L"
        st.session_state.input_air_temp = 298.4
        st.session_state.input_proc_temp = 308.3
        st.session_state.input_speed = 1420
        st.session_state.input_torque = 62.0
        st.session_state.input_wear = 215

    st.markdown("---")
    st.markdown("### Machine Operating Parameters")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Quality Variant & Ambient")
            type_options = ["L", "M", "H"]
            p_type = st.selectbox(
                "Product Type Variant:",
                options=type_options,
                index=type_options.index(st.session_state.input_type),
                help="Quality variant in dataset: L (Low, 60%), M (Medium, 30%), H (High, 10%)"
            )
            air_temp_k = st.number_input(
                "Air Temperature [K]:",
                min_value=290.0,
                max_value=310.0,
                value=float(st.session_state.input_air_temp),
                step=0.1,
                help="Ambient air temperature in Kelvin."
            )
            st.caption(f"Equivalent: **{air_temp_k - 273.15:.2f} °C**")

        with col2:
            st.markdown("#### Process Temperature & Speed")
            proc_temp_k = st.number_input(
                "Process Temperature [K]:",
                min_value=300.0,
                max_value=320.0,
                value=float(st.session_state.input_proc_temp),
                step=0.1,
                help="Manufacturing process temperature in Kelvin."
            )
            st.caption(f"Equivalent: **{proc_temp_k - 273.15:.2f} °C**")
            
            speed_rpm = st.number_input(
                "Rotational Speed [rpm]:",
                min_value=1000,
                max_value=3000,
                value=int(st.session_state.input_speed),
                step=10,
                help="Spindle rotational velocity in revolutions per minute."
            )

        with col3:
            st.markdown("#### Torque & Tool Usage")
            torque_nm = st.number_input(
                "Torque [Nm]:",
                min_value=0.0,
                max_value=90.0,
                value=float(st.session_state.input_torque),
                step=0.5,
                help="Torque produced by the spindle in Newton-meters."
            )
            
            tool_wear_min = st.number_input(
                "Tool Wear [min]:",
                min_value=0,
                max_value=300,
                value=int(st.session_state.input_wear),
                step=1,
                help="Cumulative machining wear duration in minutes."
            )

        submit_btn = st.form_submit_button("Run Failure Prediction", use_container_width=True)

    if submit_btn:
        input_data = pd.DataFrame([{
            'Type': p_type,
            'Air temperature [K]': air_temp_k,
            'Process temperature [K]': proc_temp_k,
            'Rotational speed [rpm]': speed_rpm,
            'Torque [Nm]': torque_nm,
            'Tool wear [min]': tool_wear_min
        }])
        
        # Calculate physical indicators
        temp_diff = proc_temp_k - air_temp_k
        power_watts = torque_nm * (speed_rpm * (2 * np.pi / 60))
        overstrain_val = tool_wear_min * torque_nm

        # Illustrative overstrain thresholds per product type from AI4I 2020 dataset rules
        overstrain_limits = {'L': 11000, 'M': 12000, 'H': 13000}
        os_limit = overstrain_limits.get(p_type, 11000)

        # Run model inference
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        failure_prob = probabilities[1]
        normal_prob = probabilities[0]

        st.markdown("### Prediction Results")
        res_col1, res_col2 = st.columns([3, 2])
        
        with res_col1:
            if prediction == 0:
                st.markdown(f"""
                <div class="result-normal">
                    <h2 style="margin:0; color:#15803d; font-size:1.6rem;">🟢 NORMAL (Low Estimated Failure Risk)</h2>
                    <p style="margin-top:8px; font-size:1.05rem; color:#166534;">
                        Based on the supplied operating parameters, the model estimates a low likelihood of machine failure.
                    </p>
                    <hr style="border: 0; border-top: 1px solid #bbf7d0; margin: 12px 0;">
                    <div style="font-size:0.95rem; color:#14532d;">
                        <strong>Estimated Normal Probability:</strong> {normal_prob*100:.1f}%<br>
                        <strong>Estimated Failure Risk:</strong> {failure_prob*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-danger">
                    <h2 style="margin:0; color:#b91c1c; font-size:1.6rem;">🔴 ELEVATED FAILURE RISK DETECTED</h2>
                    <p style="margin-top:8px; font-size:1.05rem; color:#991b1b;">
                        Based on the supplied operating parameters, the model classifies this input as elevated failure risk. Maintenance inspection is recommended.
                    </p>
                    <hr style="border: 0; border-top: 1px solid #fecaca; margin: 12px 0;">
                    <div style="font-size:0.95rem; color:#7f1d1d;">
                        <strong>Estimated Failure Risk:</strong> {failure_prob*100:.1f}%<br>
                        <strong>Estimated Normal Probability:</strong> {normal_prob*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Failure Probability Progress
            st.markdown("#### Estimated Failure Risk Score")
            st.progress(float(failure_prob))
            st.caption("Probability estimated by the saved Random Forest classifier from the entered operating parameters. This score does not guarantee failure or diagnose the exact root cause.")
            
            # Illustrative Dataset Rule Indicators
            st.markdown("#### Dataset Rule Indicators (Illustrative Reference)")
            st.caption("Illustrative checks reflecting the synthetic AI4I 2020 dataset generation rules (not validated industrial safety standards). The ML classifier predicts overall failure risk only.")
            rule_notes = []
            
            # 1. Heat Dissipation Rule Pattern
            if temp_diff < 8.6 and speed_rpm < 1380:
                rule_notes.append(f"⚠️ **Heat Dissipation Rule Pattern (HDF):** Temperature difference (ΔT = {temp_diff:.2f} K < 8.6 K) and rotational speed ({speed_rpm} rpm < 1,380 rpm) fall inside the dataset's illustrative HDF rule region.")
            
            # 2. Power Overload / Under-power Rule Pattern
            if power_watts > 9000:
                rule_notes.append(f"⚠️ **High Power Rule Pattern (PWF):** Calculated mechanical power ({power_watts:,.0f} W) exceeds the dataset's illustrative upper threshold (9,000 W).")
            elif power_watts < 3500:
                rule_notes.append(f"⚠️ **Low Power Rule Pattern (PWF):** Calculated mechanical power ({power_watts:,.0f} W) is below the dataset's illustrative lower threshold (3,500 W).")
                
            # 3. Overstrain Rule Pattern
            if overstrain_val > os_limit:
                rule_notes.append(f"⚠️ **Overstrain Rule Pattern (OSF):** Tool wear × Torque ({overstrain_val:,.1f} min·Nm) exceeds the dataset's illustrative threshold for Type {p_type} ({os_limit:,} min·Nm).")

            # 4. Tool Wear Rule Pattern
            if tool_wear_min >= 200:
                rule_notes.append(f"⚠️ **Tool Wear Rule Pattern (TWF):** Tool wear ({tool_wear_min} min) is within or above the dataset's illustrative replacement window (200–240 min).")
            
            if not rule_notes:
                rule_notes.append("✔ Input parameters are outside the synthetic AI4I 2020 dataset's illustrative failure-rule thresholds.")
            
            for item in rule_notes:
                st.write(item)

        with res_col2:
            st.markdown("""
            <div class="info-card">
                <h4>Derived Physical Indicators</h4>
            """, unsafe_allow_html=True)
            
            st.metric(
                "Temperature Difference (ΔT)",
                f"{temp_diff:.2f} K",
                f"{temp_diff - 8.6:.2f} K vs 8.6 K (illustrative dataset rule)"
            )
            st.metric(
                "Mechanical Power (P = τ × ω)",
                f"{power_watts:,.0f} W ({power_watts/1000:.2f} kW)",
                "Illustrative dataset band: 3,500 – 9,000 W"
            )
            st.metric(
                f"Wear × Torque (Type {p_type})",
                f"{overstrain_val:,.1f} min·Nm",
                f"Illustrative dataset rule: {os_limit:,} min·Nm"
            )
            st.caption("Mechanical power is computed with angular-speed conversion: P = Torque [Nm] × (Speed [rpm] × 2π / 60). Thresholds shown are illustrative rules from the synthetic AI4I 2020 dataset.")
            st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# PAGE 3: MACHINE DASHBOARD
# ==========================================
elif page == "Machine Dashboard":
    st.markdown("""
    <div class="header-box">
        <h1>Machine Operations Dashboard</h1>
        <p>Exploratory distributions and failure patterns from the synthetic AI4I 2020 dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    if df_raw is None:
        st.error("Dataset not found at `data/ai4i2020.csv`.")
        st.stop()

    # KPI Summary Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_records = len(df_raw)
    failures = int(df_raw['Machine failure'].sum())
    normal = total_records - failures
    fail_rate = (failures / total_records) * 100

    with kpi1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Records</div>
            <div class="metric-value">{total_records:,}</div>
            <div class="metric-sub">Simulated Records</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Normal Operations</div>
            <div class="metric-value">{normal:,}</div>
            <div class="metric-sub">{100 - fail_rate:.1f}% Normal Class</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ef4444;">
            <div class="metric-title">Recorded Failures</div>
            <div class="metric-value" style="color: #ef4444;">{failures:,}</div>
            <div class="metric-sub" style="color: #ef4444;">{fail_rate:.2f}% Failure Class</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #8b5cf6;">
            <div class="metric-title">Product Variants</div>
            <div class="metric-value">3</div>
            <div class="metric-sub">L (60%), M (30%), H (10%)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Operating Parameter & Quality Distribution Analysis")
    chart_tabs = st.tabs([
        "Product Type Failure Analysis",
        "Torque vs Speed Scatter",
        "Parameter Distributions by Status",
        "Dataset Explorer"
    ])

    with chart_tabs[0]:
        st.markdown("#### Quality Variant Comparison (Type L, M, H)")
        
        # Summary by Product Type
        type_summary = df_raw.groupby('Type').agg(
            Total=('Machine failure', 'count'),
            Normal=('Machine failure', lambda x: (x == 0).sum()),
            Failures=('Machine failure', 'sum'),
            Failure_Rate_Pct=('Machine failure', lambda x: (x.sum() / len(x)) * 100)
        ).reindex(['L', 'M', 'H'])
        
        tcol1, tcol2 = st.columns([1, 1])
        
        with tcol1:
            st.markdown("**Record & Failure Counts:**")
            st.dataframe(
                type_summary[['Total', 'Normal', 'Failures']].style.format("{:,}"),
                use_container_width=True
            )
            st.bar_chart(type_summary[['Normal', 'Failures']])
            st.caption("Distribution of Normal vs Failure records across product variants.")

        with tcol2:
            st.markdown("**Failure Rate (%) Comparison:**")
            st.dataframe(
                type_summary[['Failure_Rate_Pct']].rename(columns={'Failure_Rate_Pct': 'Failure Rate (%)'}).style.format("{:.2f}%"),
                use_container_width=True
            )
            st.bar_chart(type_summary['Failure_Rate_Pct'])
            st.caption("Variant L (Low quality) exhibits nearly double the failure rate of Variant H (3.92% vs 2.09%).")

    with chart_tabs[1]:
        st.markdown("#### Torque [Nm] vs Rotational Speed [rpm]")
        st.caption("Failures tend to cluster in high-torque and extreme-speed operating regions.")
        sample_size = min(2000, len(df_raw))
        df_sample = df_raw.sample(n=sample_size, random_state=42)
        st.scatter_chart(
            df_sample,
            x='Rotational speed [rpm]',
            y='Torque [Nm]',
            color='Machine failure',
            size=22
        )

    with chart_tabs[2]:
        st.markdown("#### Statistical Distributions by Operation Status")
        param = st.selectbox(
            "Select Operating Parameter:",
            [
                'Air temperature [K]',
                'Process temperature [K]',
                'Rotational speed [rpm]',
                'Torque [Nm]',
                'Tool wear [min]'
            ]
        )
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown(f"**Normal Operation (0) Statistics:**")
            norm_vals = df_raw[df_raw['Machine failure'] == 0][param].describe()
            st.dataframe(norm_vals.to_frame(), use_container_width=True)
        with col_c2:
            st.markdown(f"**Failure State (1) Statistics:**")
            fail_vals = df_raw[df_raw['Machine failure'] == 1][param].describe()
            st.dataframe(fail_vals.to_frame(), use_container_width=True)

    with chart_tabs[3]:
        st.markdown("#### Raw Dataset Table")
        filter_status = st.radio("Filter records:", ["All Records", "Failures Only (1)", "Normal Only (0)"], horizontal=True)
        if filter_status == "Failures Only (1)":
            display_df = df_raw[df_raw['Machine failure'] == 1]
        elif filter_status == "Normal Only (0)":
            display_df = df_raw[df_raw['Machine failure'] == 0]
        else:
            display_df = df_raw
        st.dataframe(display_df.head(100), use_container_width=True)
        st.caption(f"Showing {min(100, len(display_df))} of {len(display_df):,} matching rows.")

# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================
elif page == "Model Performance":
    st.markdown("""
    <div class="header-box">
        <h1>Model Evaluation & Performance Metrics</h1>
        <p>Quantitative validation of the Random Forest pipeline on 2,000 unseen stratified test records.</p>
    </div>
    """, unsafe_allow_html=True)

    if metrics is None:
        st.error("Metrics artifact `model/model_metrics.json` not found. Please run `python train.py` first.")
        st.stop()

    # KPI Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Accuracy</div>
            <div class="metric-value">{metrics['accuracy']*100:.2f}%</div>
            <div class="metric-sub">Overall Correct</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10b981;">
            <div class="metric-title">Precision</div>
            <div class="metric-value" style="color: #059669;">{metrics['precision']*100:.2f}%</div>
            <div class="metric-sub">Low False Alarms</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #f59e0b;">
            <div class="metric-title">Recall</div>
            <div class="metric-value" style="color: #d97706;">{metrics['recall']*100:.2f}%</div>
            <div class="metric-sub">Failures Caught</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #6366f1;">
            <div class="metric-title">F1-Score</div>
            <div class="metric-value" style="color: #4f46e5;">{metrics['f1_score']*100:.2f}%</div>
            <div class="metric-sub">Harmonic Balance</div>
        </div>
        """, unsafe_allow_html=True)
    with m5:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ec4899;">
            <div class="metric-title">ROC-AUC</div>
            <div class="metric-value" style="color: #db2777;">{metrics['roc_auc']*100:.2f}%</div>
            <div class="metric-sub">Discrimination Area</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Confusion Matrix Breakdown
    cm = metrics['confusion_matrix']
    st.markdown("### Confusion Matrix Analysis (2,000 Unseen Test Samples)")
    
    col_cm1, col_cm2 = st.columns([1, 1])
    
    with col_cm1:
        if os.path.exists("model/confusion_matrix.png"):
            st.image("model/confusion_matrix.png", use_container_width=True)
        else:
            st.write(cm['raw'])

    with col_cm2:
        st.markdown(f"""
        <div class="info-card">
            <h4>Confusion Matrix Interpretation:</h4>
            <ul>
                <li><strong>True Negatives (TN) = {cm['tn']:,}:</strong> Normal test records accurately classified as Normal.</li>
                <li><strong>False Positives (FP) = {cm['fp']}:</strong> Normal test records falsely flagged as Failure (false positive rate: <strong>0.21%</strong> across 1,932 normal test cases).</li>
                <li><strong>False Negatives (FN) = {cm['fn']}:</strong> Failure test records missed by the model (11 missed out of 68 test failure cases).</li>
                <li><strong>True Positives (TP) = {cm['tp']}:</strong> Failure test records correctly identified by the model.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Model Evaluation Curves & Feature Contributions")

    eval_tabs = st.tabs(["Feature Importance", "ROC Curve", "Precision-Recall Curve"])
    
    with eval_tabs[0]:
        st.markdown("#### Random Forest Feature Importance")
        st.caption("Relative contribution of each input/derived feature to the Random Forest ensemble:")
        if os.path.exists("model/feature_importance.png"):
            st.image("model/feature_importance.png", use_container_width=True)
        elif df_importance is not None:
            st.dataframe(df_importance, use_container_width=True)
            
    with eval_tabs[1]:
        st.markdown("#### Receiver Operating Characteristic (ROC) Curve")
        st.caption("True Positive Rate vs False Positive Rate across classification thresholds:")
        if os.path.exists("model/roc_curve.png"):
            st.image("model/roc_curve.png", use_container_width=True)

    with eval_tabs[2]:
        st.markdown("#### Precision-Recall Curve")
        st.caption("Important evaluation metric for imbalanced datasets (3.39% failure rate):")
        if os.path.exists("model/precision_recall_curve.png"):
            st.image("model/precision_recall_curve.png", use_container_width=True)
        else:
            st.info("Precision-Recall Curve artifact will appear here after training.")
