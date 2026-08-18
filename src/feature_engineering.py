"""
Feature engineering module for Customer Retention Intelligence.
Generates meaningful business-oriented features for exploratory analytics,
segmentation, and risk profiling without adding redundant noise.
"""

import pandas as pd
import numpy as np


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived business features from the raw customer attributes:
    - TenureGroup: Binned customer tenure cohorts.
    - MonthlyChargeBand: Spending tier segments.
    - ServiceCount: Total active value-add services subscribed.
    - HasSecurityOrSupport: Indicator for key churn-protecting services.
    - HasStreaming: Indicator for entertainment streaming bundle.
    - IsMonthToMonth: Indicator for no-commitment contract.
    - IsAutoPay: Indicator for automated payment method.
    """
    enriched = df.copy()

    # 1. Tenure Group Cohorts
    if "tenure" in enriched.columns:
        bins = [-1, 12, 24, 48, 72]
        labels = ["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]
        enriched["TenureGroup"] = pd.cut(enriched["tenure"], bins=bins, labels=labels)

    # 2. Monthly Charge Spending Bands
    if "MonthlyCharges" in enriched.columns:
        charge_bins = [0, 35, 70, 95, 200]
        charge_labels = ["Low (<$35)", "Medium ($35-$70)", "High ($70-$95)", "Very High (>$95)"]
        enriched["MonthlyChargeBand"] = pd.cut(enriched["MonthlyCharges"], bins=charge_bins, labels=charge_labels)

    # 3. Active Service Count
    service_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]
    present_service_cols = [col for col in service_cols if col in enriched.columns]
    if present_service_cols:
        enriched["ServiceCount"] = (
            enriched[present_service_cols]
            .apply(lambda row: sum(row == "Yes"), axis=1)
        )

    # 4. Security or Tech Support (Strong Churn Shield)
    if "OnlineSecurity" in enriched.columns and "TechSupport" in enriched.columns:
        enriched["HasSecurityOrSupport"] = (
            (enriched["OnlineSecurity"] == "Yes") | (enriched["TechSupport"] == "Yes")
        ).astype(int)

    # 5. Streaming Services Bundle
    if "StreamingTV" in enriched.columns and "StreamingMovies" in enriched.columns:
        enriched["HasStreaming"] = (
            (enriched["StreamingTV"] == "Yes") | (enriched["StreamingMovies"] == "Yes")
        ).astype(int)

    # 6. Month-to-Month Contract Indicator
    if "Contract" in enriched.columns:
        enriched["IsMonthToMonth"] = (enriched["Contract"] == "Month-to-month").astype(int)

    # 7. Automated Payment Indicator
    if "PaymentMethod" in enriched.columns:
        enriched["IsAutoPay"] = enriched["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)

    return enriched
