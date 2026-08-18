"""
Customer Retention Intelligence — Main Streamlit Dashboard
============================================================
A modern, executive-grade customer retention and churn intelligence platform.
"""

import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.config import (
    RAW_DATA_PATH,
    METRICS_JSON_PATH,
    SHAP_DATA_PATH,
    SUMMARY_STATS_PATH,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    SEGMENTS,
    COLORS
)
from src.data_processing import load_raw_data, clean_data
from src.feature_engineering import add_derived_features
from src.segmentation import segment_dataframe, calculate_segment_metrics, get_risk_category
from src.prediction import predict_single_customer, load_model_pipeline
from app.components.metrics import render_kpi_card, get_risk_badge_html, get_segment_badge_html
from app.components.charts import (
    create_donut_chart,
    create_churn_by_category_bar,
    create_segmentation_scatter,
    create_roc_curve_chart,
    create_threshold_tradeoff_chart,
    create_confusion_matrix_heatmap,
    create_feature_importance_bar,
    create_local_shap_waterfall_bar
)
from app.components.recommendations import render_retention_strategy_card

# Load CSS Styles
css_path = Path(__file__).parent / "styles.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_data
def get_cached_data():
    """Load and prepare baseline dataset for analytics views."""
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw, drop_id=False)
    df_enriched = add_derived_features(df_clean)
    return df_enriched


@st.cache_data
def get_cached_metrics():
    """Load precomputed model evaluation benchmarks."""
    if METRICS_JSON_PATH.exists():
        with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def get_cached_shap():
    """Load authentic test-set SHAP data."""
    if SHAP_DATA_PATH.exists():
        return joblib.load(SHAP_DATA_PATH)
    return None


@st.cache_data
def get_cached_segmented_data():
    """Score full dataset with Random Forest and assign 2x2 segmentation."""
    df = get_cached_data()
    pipeline = load_model_pipeline("Random Forest")
    feature_cols = [
        "tenure", "MonthlyCharges", "TotalCharges", "gender", "SeniorCitizen",
        "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"
    ]
    df_input = df[feature_cols].copy()
    probas = pipeline.predict_proba(df_input)[:, 1]
    df_scored = df.copy()
    df_scored["churn_probability"] = probas
    return segment_dataframe(df_scored, prob_col="churn_probability")


# ---------------------------------------------------------
# Sidebar Navigation & Settings
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1.25rem 0;">
        <div style="font-size: 1.4rem; font-weight: 800; font-family: 'Outfit', sans-serif; color: #F8FAFC;">
            🛡️ Retention Intelligence
        </div>
        <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 0.2rem;">
            Customer Churn & Strategy Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    nav_choice = st.radio(
        "Navigation",
        [
            "📊 Executive Overview",
            "🎯 Customer Risk Predictor",
            "👥 Customer Segmentation",
            "📈 Churn Analytics",
            "🤖 Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### ⚙️ Engine Settings")
    selected_model = st.selectbox(
        "Active ML Model",
        ["Random Forest", "XGBoost", "Logistic Regression"],
        index=0,
        help="Select the classification model used for real-time scoring and inference."
    )

    st.markdown(f"""
    <div style="background: rgba(30, 41, 59, 0.5); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 0.85rem; font-size: 0.78rem; color: #94A3B8;">
        <strong>Risk Thresholds:</strong><br>
        • <span style="color:#10B981;">Low:</span> &lt; {int(LOW_RISK_THRESHOLD*100)}%<br>
        • <span style="color:#F59E0B;">Medium:</span> {int(LOW_RISK_THRESHOLD*100)}% - {int(HIGH_RISK_THRESHOLD*100)}%<br>
        • <span style="color:#EF4444;">High:</span> &ge; {int(HIGH_RISK_THRESHOLD*100)}%
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# VIEW 1: EXECUTIVE OVERVIEW
# ---------------------------------------------------------
if nav_choice == "📊 Executive Overview":
    st.title("📊 Executive Retention Overview")
    st.markdown("High-level portfolio health, churn hazard metrics, and primary revenue exposure.")

    df = get_cached_data()
    total_cust = len(df)
    churn_count = (df["Churn"] == 1).sum()
    churn_rate = (churn_count / total_cust) * 100
    monthly_rev = df["MonthlyCharges"].sum()
    
    # Revenue at risk based on churn rate
    churn_rev_loss = df[df["Churn"] == 1]["MonthlyCharges"].sum()

    # KPI Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Total Customers", f"{total_cust:,}", "Monitored accounts", "default")
    with col2:
        render_kpi_card("Portfolio Churn Rate", f"{churn_rate:.1f}%", f"{churn_count:,} churned subscribers", "danger", badge_text="Elevated", badge_class="badge-high-risk")
    with col3:
        render_kpi_card("Monthly Revenue Exposure", f"${churn_rev_loss:,.0f}", f"Of ${monthly_rev:,.0f}/mo total spend", "warning", badge_text="Critical", badge_class="badge-medium-risk")
    with col4:
        render_kpi_card("Top Churn Hazard", "Month-to-Month", "42.7% Churn vs 2.8% 2-Yr", "danger")

    st.markdown("---")

    # Primary Macro Charts
    row1_c1, row1_c2 = st.columns([1, 1.4])
    with row1_c1:
        st.plotly_chart(create_donut_chart(churn_rate, "Overall Churn Distribution"), use_container_width=True)

    with row1_c2:
        st.plotly_chart(create_churn_by_category_bar(df, "Contract", "Churn Rate by Contract Commitment (%)"), use_container_width=True)

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.plotly_chart(create_churn_by_category_bar(df, "TenureGroup", "Churn Rate by Customer Tenure Cohort (%)"), use_container_width=True)

    with row2_c2:
        st.plotly_chart(create_churn_by_category_bar(df, "MonthlyChargeBand", "Churn Rate by Monthly Spending Tier (%)"), use_container_width=True)

    st.markdown("""
    <div class="callout-info">
        <strong>💡 Strategic Executive Takeaway:</strong> 
        Over <strong>55%</strong> of the customer base is on non-committed month-to-month contracts, driving the vast majority of churn. 
        Focusing retention marketing on first-year accounts with monthly charges above $70 provides the highest ROI per intervention.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# VIEW 2: CUSTOMER RISK PREDICTOR
# ---------------------------------------------------------
elif nav_choice == "🎯 Customer Risk Predictor":
    st.title("🎯 Customer Risk Predictor & Retention Engine")
    st.markdown("Enter or load customer account attributes to generate real-time churn probability, SHAP feature attributions, and a tailored retention playbook.")

    # 1-Click Customer Persona Presets for fast testing/demos
    st.markdown("#### ⚡ 1-Click Customer Persona Presets")
    preset_cols = st.columns(4)

    # Preset profiles
    personas = {
        "fiber_high_risk": {
            "name": "🚨 High-Risk Fiber Streamer",
            "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
            "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
            "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 89.85, "TotalCharges": 269.55
        },
        "loyal_vip": {
            "name": "💎 Loyal 2-Year Contract VIP",
            "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
            "tenure": 65, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
            "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Two year",
            "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 105.50, "TotalCharges": 6857.50
        },
        "budget_onboarding": {
            "name": "⚠️ New DSL Onboarding",
            "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
            "tenure": 6, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
            "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
            "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 50.35, "TotalCharges": 302.10
        },
        "stable_baseline": {
            "name": "🔄 Stable 1-Year Family",
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
            "tenure": 36, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
            "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "One year",
            "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 72.40, "TotalCharges": 2606.40
        }
    }

    if "form_data" not in st.session_state:
        st.session_state.form_data = personas["fiber_high_risk"]

    for idx, (p_key, p_val) in enumerate(personas.items()):
        with preset_cols[idx]:
            if st.button(p_val["name"], key=f"btn_{p_key}", use_container_width=True):
                st.session_state.form_data = p_val
                st.rerun()

    st.markdown("---")

    fd = st.session_state.form_data

    # 3-Column Input Form
    with st.form("churn_prediction_form"):
        st.markdown("### 📋 Customer Profile Parameters")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("##### 👤 Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"], index=0 if fd.get("gender") == "Male" else 1)
            senior = st.selectbox("Senior Citizen", [0, 1], index=int(fd.get("SeniorCitizen", 0)), format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"], index=0 if fd.get("Partner") == "Yes" else 1)
            dependents = st.selectbox("Dependents", ["Yes", "No"], index=0 if fd.get("Dependents") == "Yes" else 1)
            tenure = st.slider("Customer Tenure (Months)", 0, 72, int(fd.get("tenure", 12)))

        with c2:
            st.markdown("##### 🌐 Services Subscribed")
            phone = st.selectbox("Phone Service", ["Yes", "No"], index=0 if fd.get("PhoneService") == "Yes" else 1)
            multlines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"], index=["Yes", "No", "No phone service"].index(fd.get("MultipleLines", "No")))
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(fd.get("InternetService", "Fiber optic")))
            security = st.selectbox("Online Security", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("OnlineSecurity", "No")))
            backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("OnlineBackup", "No")))
            device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("DeviceProtection", "No")))
            support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("TechSupport", "No")))
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("StreamingTV", "No")))
            streaming_mov = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(fd.get("StreamingMovies", "No")))

        with c3:
            st.markdown("##### 💳 Contract & Billing")
            contract = st.selectbox("Contract Duration", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(fd.get("Contract", "Month-to-month")))
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if fd.get("PaperlessBilling") == "Yes" else 1)
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(fd.get("PaymentMethod", "Electronic check")))
            monthly = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=150.0, value=float(fd.get("MonthlyCharges", 70.0)), step=0.5)
            total = st.number_input("Total Lifetime Charges ($)", min_value=0.0, max_value=10000.0, value=float(fd.get("TotalCharges", float(monthly * max(1, tenure)))), step=10.0)

        submit_btn = st.form_submit_button("⚡ Predict Churn Risk & Generate Strategy", use_container_width=True)

    # Perform Prediction
    customer_dict = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multlines,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": device, "TechSupport": support, "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_mov, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
    }

    # Run inference
    with st.spinner("Analyzing customer risk profile and computing SHAP attributions..."):
        result = predict_single_customer(customer_dict, model_name=selected_model, compute_shap=True)

    prob = result["churn_probability"]
    risk_level = result["risk_level"]
    segment_info = result["segment"]
    strategy = result["retention_strategy"]
    shap_info = result["shap_drivers"]

    st.markdown("---")
    st.markdown("### 📊 Prediction & Risk Assessment")

    res_c1, res_c2, res_c3 = st.columns([1, 1, 1.2])
    with res_c1:
        render_kpi_card(
            "Churn Probability",
            f"{prob*100:.1f}%",
            f"Evaluated via {selected_model}",
            card_type="danger" if risk_level == "High Risk" else "warning" if risk_level == "Medium Risk" else "success",
            badge_text=risk_level,
            badge_class="badge-high-risk" if risk_level == "High Risk" else "badge-medium-risk" if risk_level == "Medium Risk" else "badge-low-risk"
        )
    with res_c2:
        render_kpi_card(
            "Customer Segment",
            segment_info["segment_name"],
            f"Value Tier: {segment_info['value_tier']}",
            card_type="default",
            badge_text=segment_info["priority"],
            badge_class="badge-vip"
        )
    with res_c3:
        st.markdown(f"""
        <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 1.25rem;">
            <div style="font-size: 0.85rem; font-weight: 700; color: #94A3B8; text-transform: uppercase;">Key Risk Factor Summary</div>
            <div style="margin-top: 0.5rem; font-size: 0.9rem; color: #E2E8F0;">
                • Contract: <strong>{contract}</strong><br>
                • Service Duration: <strong>{tenure} months</strong><br>
                • Monthly Rate: <strong>${monthly:.2f}/mo</strong><br>
                • Tech Support: <strong>{support}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Local SHAP Waterfall Chart
    if shap_info.get("waterfall_data"):
        st.plotly_chart(create_local_shap_waterfall_bar(shap_info["waterfall_data"]), use_container_width=True)

    # Render Strategy Card
    render_retention_strategy_card(strategy)


# ---------------------------------------------------------
# VIEW 3: CUSTOMER SEGMENTATION
# ---------------------------------------------------------
elif nav_choice == "👥 Customer Segmentation":
    st.title("👥 Customer Value vs. Risk Segmentation")
    st.markdown("Strategic 2x2 portfolio segmentation mapping customer lifetime revenue against predicted churn hazard.")

    df_segmented = get_cached_segmented_data()
    seg_metrics = calculate_segment_metrics(df_segmented)

    # Segment KPI Cards
    kpi_cols = st.columns(4)
    for idx, row in seg_metrics.iterrows():
        with kpi_cols[idx]:
            card_style = "danger" if row["Segment Code"] == "HV_HR" else "warning" if row["Segment Code"] == "LV_HR" else "success" if row["Segment Code"] == "HV_LR" else "default"
            badge_style = "badge-high-risk" if row["Segment Code"] == "HV_HR" else "badge-medium-risk" if row["Segment Code"] == "LV_HR" else "badge-low-risk"
            render_kpi_card(
                row["Segment Name"],
                f"{row['Customer Count']:,}",
                f"{row['% of Total']}% of base (${row['Monthly Rev at Risk ($)']:,.0f}/mo at risk)",
                card_type=card_style,
                badge_text=row["Priority"],
                badge_class=badge_style
            )

    st.markdown("---")

    # 2x2 Scatter Chart
    st.plotly_chart(create_segmentation_scatter(df_segmented), use_container_width=True)

    # Aggregate Segment Performance Table
    st.markdown("### 📊 Segment Portfolio Metrics")
    st.dataframe(
        seg_metrics.style.format({
            "% of Total": "{:.1f}%",
            "Avg Monthly Spend ($)": "${:.2f}",
            "Total Monthly Rev ($)": "${:,.2f}",
            "Monthly Rev at Risk ($)": "${:,.2f}",
            "Avg Churn Risk (%)": "{:.1f}%",
            "Avg Tenure (Months)": "{:.1f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.markdown("### 🎯 Strategic Playbooks by Segment")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown("""
        <div class="strategy-box">
            <h4 style="color: #EF4444; margin: 0 0 0.5rem 0;">🚨 VIP Retention Priority (High Value / High Risk)</h4>
            <strong>Objective:</strong> Immediate churn rescue & ARR protection.<br>
            <strong>Tactics:</strong> Dedicated CSM 1-on-1 calls, tailored 15% discount on 1-year contract renewals, free VIP Tech Support.
        </div>
        <div class="strategy-box">
            <h4 style="color: #F59E0B; margin: 0 0 0.5rem 0;">⚠️ At-Risk Entry Tier (Low Value / High Risk)</h4>
            <strong>Objective:</strong> Low-cost digital retention & habituation.<br>
            <strong>Tactics:</strong> Automated in-app promotional discount on auto-pay, onboarding assistance, 3-month free security trial.
        </div>
        """, unsafe_allow_html=True)

    with s_col2:
        st.markdown("""
        <div class="strategy-box">
            <h4 style="color: #10B981; margin: 0 0 0.5rem 0;">💎 Core Loyalists (High Value / Low Risk)</h4>
            <strong>Objective:</strong> Advocacy, retention defense & expansion.<br>
            <strong>Tactics:</strong> VIP loyalty perks, early access to new service tiers, friend referral bonuses ($50 bill credits).
        </div>
        <div class="strategy-box">
            <h4 style="color: #3B82F6; margin: 0 0 0.5rem 0;">🔄 Stable Base (Low Value / Low Risk)</h4>
            <strong>Objective:</strong> Cross-sell value add & steady revenue.<br>
            <strong>Tactics:</strong> Contextual add-on offers (Cloud Backup, Device Care) to organically increase ARPU.
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------
# VIEW 4: CHURN ANALYTICS
# ---------------------------------------------------------
elif nav_choice == "📈 Churn Analytics":
    st.title("📈 Exploratory Churn Analytics")
    st.markdown("Interactive exploration of demographic, billing, and technical service churn drivers.")

    df = get_cached_data()

    # Interactive Category Selector
    category_option = st.selectbox(
        "Select Feature Dimension to Inspect",
        [
            "Contract Type",
            "Internet Service",
            "Tech Support",
            "Online Security",
            "Payment Method",
            "Tenure Cohorts",
            "Monthly Charge Bands",
            "Senior Citizen Status",
            "Dependents"
        ]
    )

    column_mapping = {
        "Contract Type": "Contract",
        "Internet Service": "InternetService",
        "Tech Support": "TechSupport",
        "Online Security": "OnlineSecurity",
        "Payment Method": "PaymentMethod",
        "Tenure Cohorts": "TenureGroup",
        "Monthly Charge Bands": "MonthlyChargeBand",
        "Senior Citizen Status": "SeniorCitizen",
        "Dependents": "Dependents"
    }

    selected_col = column_mapping[category_option]

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.plotly_chart(
            create_churn_by_category_bar(df, selected_col, f"Churn Rate by {category_option} (%)", horizontal=True),
            use_container_width=True
        )

    with c2:
        # Data Breakdown Table
        stats = df.groupby(selected_col).agg(
            Total_Customers=("Churn", "count"),
            Churned_Customers=("Churn", lambda x: (x == 1).sum() if x.dtype != object else (x == "Yes").sum()),
            Avg_Monthly_Spend=("MonthlyCharges", "mean"),
            Avg_Tenure=("tenure", "mean")
        ).reset_index()
        stats["Churn_Rate_Pct"] = (stats["Churned_Customers"] / stats["Total_Customers"]) * 100

        st.markdown(f"##### 📋 Breakdown Table: {category_option}")
        st.dataframe(
            stats.style.format({
                "Total_Customers": "{:,}",
                "Churned_Customers": "{:,}",
                "Avg_Monthly_Spend": "${:.2f}",
                "Avg_Tenure": "{:.1f} mo",
                "Churn_Rate_Pct": "{:.1f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")
    st.markdown("### 🔍 Multi-Dimensional Churn Analysis")
    m_c1, m_c2 = st.columns(2)
    with m_c1:
        st.plotly_chart(create_churn_by_category_bar(df, "PaymentMethod", "Churn Rate by Payment Method (%)"), use_container_width=True)
    with m_c2:
        st.plotly_chart(create_churn_by_category_bar(df, "TechSupport", "Churn Rate by Technical Support Coverage (%)"), use_container_width=True)


# ---------------------------------------------------------
# VIEW 5: MODEL INSIGHTS
# ---------------------------------------------------------
elif nav_choice == "🤖 Model Insights":
    st.title("🤖 Machine Learning & Explainability Benchmarks")
    st.markdown("Comprehensive evaluation metrics, ROC/PR curves, threshold trade-offs, and authentic SHAP global feature importances.")

    metrics = get_cached_metrics()
    shap_data = get_cached_shap()

    if not metrics:
        st.warning("Model metrics not found. Please train models via `src/model_training.py`.")
        st.stop()

    # Benchmark Comparison Table
    st.markdown("### 🏆 Model Comparison Benchmark (30% Test Partition)")
    comp_records = []
    for m_name, m_val in metrics.items():
        comp_records.append({
            "Model": m_name,
            "ROC-AUC": m_val["roc_auc"],
            "Recall (Churn)": m_val["recall"],
            "Precision": m_val["precision"],
            "F1-Score": m_val["f1_score"],
            "Accuracy": m_val["accuracy"],
            "Brier Score": m_val["brier_score"]
        })
    df_comp = pd.DataFrame(comp_records).sort_values("ROC-AUC", ascending=False)
    st.dataframe(
        df_comp.style.format({
            "ROC-AUC": "{:.3f}",
            "Recall (Churn)": "{:.3f}",
            "Precision": "{:.3f}",
            "F1-Score": "{:.3f}",
            "Accuracy": "{:.3f}",
            "Brier Score": "{:.3f}"
        }).highlight_max(subset=["ROC-AUC", "Recall (Churn)", "F1-Score"], color="#1E3A8A"),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    <div class="callout-info">
        <strong>⚖️ Metric Selection Rationale:</strong> 
        In customer churn prediction, <strong>Recall</strong> is prioritized over raw accuracy because the business cost of a 
        <strong>False Negative</strong> (failing to detect a customer who churns, losing their recurring revenue) is substantially 
        higher than a <strong>False Positive</strong> (offering an unnecessary retention perk to a loyal customer).
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ROC & PR Curves
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(create_roc_curve_chart(metrics), use_container_width=True)
    with c2:
        # Precision-Recall Curve
        st.plotly_chart(create_threshold_tradeoff_chart(metrics[selected_model]["threshold_tradeoffs"], selected_model), use_container_width=True)

    st.markdown("---")

    # Confusion Matrix & Global SHAP
    cm_col, shap_col = st.columns([1, 1.3])
    with cm_col:
        st.plotly_chart(create_confusion_matrix_heatmap(metrics[selected_model]["confusion_matrix"], selected_model), use_container_width=True)

    with shap_col:
        if shap_data and "global_importance" in shap_data:
            st.plotly_chart(create_feature_importance_bar(shap_data["global_importance"], top_n=12), use_container_width=True)
        else:
            st.info("SHAP global importance data is loading or not generated.")