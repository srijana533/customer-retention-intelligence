"""
Customer segmentation module for Customer Retention Intelligence.
Implements a 2x2 Value vs. Risk business matrix using authentic customer
attributes (Monthly Charges, Total Charges, and predicted Churn Probability).
"""

from typing import Dict, Any, Union
import pandas as pd
import numpy as np

from src.config import (
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    HIGH_VALUE_MONTHLY_THRESHOLD,
    HIGH_VALUE_TOTAL_THRESHOLD,
    SEGMENTS,
    COLORS
)


def get_risk_category(
    probability: float,
    low_thresh: float = LOW_RISK_THRESHOLD,
    high_thresh: float = HIGH_RISK_THRESHOLD
) -> str:
    """
    Categorize churn probability into Low, Medium, or High Risk.
    Configurable via thresholds without hardcoding.
    """
    if probability >= high_thresh:
        return "High Risk"
    elif probability >= low_thresh:
        return "Medium Risk"
    else:
        return "Low Risk"


def get_risk_badge_color(risk_level: str) -> str:
    """
    Return the corresponding hex color for a given risk level.
    """
    mapping = {
        "High Risk": COLORS["high_risk"],
        "Medium Risk": COLORS["medium_risk"],
        "Low Risk": COLORS["low_risk"]
    }
    return mapping.get(risk_level, COLORS["primary"])


def classify_customer_value(
    row: Union[pd.Series, dict],
    monthly_thresh: float = HIGH_VALUE_MONTHLY_THRESHOLD,
    total_thresh: float = HIGH_VALUE_TOTAL_THRESHOLD
) -> str:
    """
    Determine customer value tier based on MonthlyCharges and TotalCharges:
    - High Value: MonthlyCharges >= threshold or TotalCharges >= threshold
    - Standard/Low Value: Below threshold
    """
    monthly = float(row.get("MonthlyCharges", 0))
    total = float(row.get("TotalCharges", 0))

    if monthly >= monthly_thresh or total >= total_thresh:
        return "High Value"
    return "Standard Value"


def assign_customer_segment(
    probability: float,
    customer_data: Union[pd.Series, dict],
    low_risk_thresh: float = LOW_RISK_THRESHOLD,
    high_risk_thresh: float = HIGH_RISK_THRESHOLD
) -> Dict[str, Any]:
    """
    Assign a 2x2 Value vs. Risk segment to a single customer record.
    """
    risk_level = get_risk_category(probability, low_risk_thresh, high_risk_thresh)
    value_tier = classify_customer_value(customer_data)

    is_high_risk = risk_level in ["High Risk", "Medium Risk"]
    is_high_val = value_tier == "High Value"

    if is_high_val and is_high_risk:
        code = "HV_HR"
    elif is_high_val and not is_high_risk:
        code = "HV_LR"
    elif not is_high_val and is_high_risk:
        code = "LV_HR"
    else:
        code = "LV_LR"

    segment_meta = SEGMENTS[code]

    return {
        "segment_code": code,
        "segment_name": segment_meta["name"],
        "value_tier": value_tier,
        "risk_level": risk_level,
        "priority": segment_meta["priority"],
        "badge_color": segment_meta["badge_color"],
        "description": segment_meta["description"]
    }


def segment_dataframe(
    df: pd.DataFrame,
    prob_col: str = "churn_probability"
) -> pd.DataFrame:
    """
    Apply segmentation across an entire DataFrame with precomputed churn probabilities.
    """
    segmented = df.copy()

    # Risk level assignment
    segmented["Risk_Level"] = segmented[prob_col].apply(get_risk_category)

    # Value tier assignment
    segmented["Value_Tier"] = segmented.apply(classify_customer_value, axis=1)

    # 2x2 Segment code
    def get_code(row):
        is_hr = row["Risk_Level"] in ["High Risk", "Medium Risk"]
        is_hv = row["Value_Tier"] == "High Value"
        if is_hv and is_hr:
            return "HV_HR"
        elif is_hv and not is_hr:
            return "HV_LR"
        elif not is_hv and is_hr:
            return "LV_HR"
        else:
            return "LV_LR"

    segmented["Segment_Code"] = segmented.apply(get_code, axis=1)
    segmented["Segment_Name"] = segmented["Segment_Code"].apply(lambda c: SEGMENTS[c]["name"])
    segmented["Segment_Priority"] = segmented["Segment_Code"].apply(lambda c: SEGMENTS[c]["priority"])
    segmented["Segment_Color"] = segmented["Segment_Code"].apply(lambda c: SEGMENTS[c]["badge_color"])

    return segmented


def calculate_segment_metrics(df_segmented: pd.DataFrame) -> pd.DataFrame:
    """
    Generate aggregate business summary for each customer segment.
    """
    records = []
    for code, meta in SEGMENTS.items():
        subset = df_segmented[df_segmented["Segment_Code"] == code]
        count = len(subset)
        pct_customers = (count / len(df_segmented) * 100) if len(df_segmented) > 0 else 0
        total_monthly_rev = subset["MonthlyCharges"].sum() if "MonthlyCharges" in subset.columns else 0
        avg_monthly_charge = subset["MonthlyCharges"].mean() if count > 0 and "MonthlyCharges" in subset.columns else 0
        avg_tenure = subset["tenure"].mean() if count > 0 and "tenure" in subset.columns else 0
        avg_churn_prob = subset["churn_probability"].mean() if count > 0 and "churn_probability" in subset.columns else 0

        # Estimated monthly revenue at risk (MonthlyCharges * churn_probability)
        monthly_rev_at_risk = (
            (subset["MonthlyCharges"] * subset["churn_probability"]).sum()
            if count > 0 and "MonthlyCharges" in subset.columns and "churn_probability" in subset.columns
            else 0
        )

        records.append({
            "Segment Code": code,
            "Segment Name": meta["name"],
            "Priority": meta["priority"],
            "Customer Count": count,
            "% of Total": round(pct_customers, 1),
            "Avg Monthly Spend ($)": round(avg_monthly_charge, 2),
            "Total Monthly Rev ($)": round(total_monthly_rev, 2),
            "Monthly Rev at Risk ($)": round(monthly_rev_at_risk, 2),
            "Avg Churn Risk (%)": round(avg_churn_prob * 100, 1),
            "Avg Tenure (Months)": round(avg_tenure, 1)
        })

    return pd.DataFrame(records)
