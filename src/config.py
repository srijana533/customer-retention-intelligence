"""
Configuration module for Customer Retention Intelligence.
Centralizes all feature definitions, risk thresholds, segmentation rules,
and color constants.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
APP_DIR = PROJECT_ROOT / "app"

# Data Files
RAW_DATA_PATH = DATA_DIR / "Telco_Customer_Churn.csv"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
SHAP_DATA_PATH = MODELS_DIR / "shap_test_data.pkl"
SUMMARY_STATS_PATH = REPORTS_DIR / "churn_summary_stats.json"

# Column Definitions
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

ALL_FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Configurable Churn Risk Thresholds
LOW_RISK_THRESHOLD = 0.30      # 0% to 30% -> Low Risk
HIGH_RISK_THRESHOLD = 0.60     # 60% to 100% -> High Risk (30% to 60% is Medium Risk)

# Customer Value Thresholds for Segmentation
# Derived directly from dataset distribution (Median Monthly Charges ~ $70, Median TotalCharges ~ $1400)
HIGH_VALUE_MONTHLY_THRESHOLD = 70.0
HIGH_VALUE_TOTAL_THRESHOLD = 1400.0

# UI & Visualization Colors
COLORS = {
    "primary": "#3B82F6",       # Modern Blue
    "secondary": "#6366F1",     # Indigo
    "accent": "#06B6D4",        # Cyan
    "low_risk": "#10B981",      # Emerald Green
    "medium_risk": "#F59E0B",   # Amber / Orange
    "high_risk": "#EF4444",     # Crimson Red
    "background_dark": "#0F172A",
    "card_dark": "#1E293B",
    "text_light": "#F8FAFC",
    "text_muted": "#94A3B8"
}

# Segment Definitions
SEGMENTS = {
    "HV_HR": {
        "name": "VIP Retention Priority",
        "description": "High revenue customer with high churn risk. Immediate retention outreach needed.",
        "badge_color": "#EF4444",
        "priority": "P1 - Critical"
    },
    "HV_LR": {
        "name": "Core Loyalists",
        "description": "High revenue customer with low churn risk. Protect, nurture, and explore upsell.",
        "badge_color": "#10B981",
        "priority": "P3 - Nurture"
    },
    "LV_HR": {
        "name": "At-Risk Entry Tier",
        "description": "Lower spend customer with high churn risk. Target with automated/digital campaigns.",
        "badge_color": "#F59E0B",
        "priority": "P2 - Automated Action"
    },
    "LV_LR": {
        "name": "Stable Base",
        "description": "Low spend customer with low churn risk. Maintain service quality and cross-sell.",
        "badge_color": "#3B82F6",
        "priority": "P4 - Baseline"
    }
}
