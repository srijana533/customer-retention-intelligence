"""
Prediction and inference engine for Customer Retention Intelligence.
Provides high-performance single-customer and batch scoring,
dynamic SHAP feature contribution breakdown, risk classification,
and retention strategy generation.
"""

from typing import Dict, Any, Union, List, Optional
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import shap

from src.config import (
    MODELS_DIR,
    ALL_FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)
from src.segmentation import assign_customer_segment, get_risk_category
from src.retention_strategy import generate_retention_strategy

# Cache loaded models in memory
_MODEL_CACHE: Dict[str, Any] = {}


def load_model_pipeline(model_name: str = "Random Forest"):
    """
    Load a trained model pipeline from disk with in-memory caching.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    file_mapping = {
        "Logistic Regression": "logistic_model.pkl",
        "Random Forest": "rf_model.pkl",
        "XGBoost": "xgb_model.pkl"
    }

    filename = file_mapping.get(model_name, "rf_model.pkl")
    model_path = MODELS_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}. Please run src/model_training.py first.")

    pipeline = joblib.load(model_path)
    _MODEL_CACHE[model_name] = pipeline
    return pipeline


def format_customer_input(customer_input: Union[pd.Series, dict, pd.DataFrame]) -> pd.DataFrame:
    """
    Ensure input data matches the exact feature schema required by the pipeline.
    """
    if isinstance(customer_input, dict):
        df = pd.DataFrame([customer_input])
    elif isinstance(customer_input, pd.Series):
        df = pd.DataFrame([customer_input.to_dict()])
    else:
        df = customer_input.copy()

    # Verify all expected columns exist
    for col in ALL_FEATURE_COLUMNS:
        if col not in df.columns:
            if col in NUMERICAL_FEATURES:
                df[col] = 0.0
            else:
                df[col] = "No"

    # Enforce data types
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0).astype(float)
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    return df[ALL_FEATURE_COLUMNS]


def predict_single_customer(
    customer_input: Union[pd.Series, dict, pd.DataFrame],
    model_name: str = "Random Forest",
    compute_shap: bool = True
) -> Dict[str, Any]:
    """
    Run full end-to-end inference for a single customer:
    1. Validate and format input features
    2. Predict churn probability
    3. Categorize risk level
    4. Compute 2x2 Value-vs-Risk customer segment
    5. Compute local SHAP waterfall feature attributions (top churn drivers / protectors)
    6. Generate actionable retention recommendations
    """
    pipeline = load_model_pipeline(model_name)
    df_input = format_customer_input(customer_input)
    customer_dict = df_input.iloc[0].to_dict()

    # Predict churn probability
    proba = float(pipeline.predict_proba(df_input)[0, 1])
    risk_level = get_risk_category(proba)

    # Assign 2x2 customer segment
    segment_info = assign_customer_segment(proba, customer_dict)

    # Local SHAP Explainability
    shap_factors_increase = []
    shap_factors_decrease = []
    shap_waterfall_data = None

    if compute_shap:
        try:
            preprocessor = pipeline.named_steps.get("preprocessor")
            classifier = pipeline.named_steps.get("model") or pipeline.named_steps.get("classifier")

            if preprocessor and classifier:
                X_transformed = preprocessor.transform(df_input)
                raw_feature_names = list(preprocessor.get_feature_names_out())
                feature_names = [
                    f.replace("num__", "").replace("cat__", "")
                    for f in raw_feature_names
                ]

                # Choose appropriate explainer
                if model_name in ["Random Forest", "XGBoost"]:
                    explainer = shap.TreeExplainer(classifier)
                    shap_explanation = explainer(X_transformed)
                    if len(shap_explanation.shape) == 3:
                        vals = shap_explanation.values[0, :, 1]
                        base_val = float(shap_explanation.base_values[0, 1])
                    else:
                        vals = shap_explanation.values[0]
                        base_val = float(shap_explanation.base_values[0])
                else:  # Linear Explainer for Logistic Regression
                    # Logistic Regression coefficients
                    coefs = classifier.coef_[0]
                    vals = X_transformed[0] * coefs
                    base_val = float(classifier.intercept_[0])

                # Build attribution records
                contribs = []
                for fname, val in zip(feature_names, vals):
                    contribs.append({
                        "feature": fname,
                        "shap_value": round(float(val), 4)
                    })

                contribs_sorted = sorted(contribs, key=lambda x: abs(x["shap_value"]), reverse=True)

                # Positive SHAP = increases churn risk
                shap_factors_increase = [
                    f"{c['feature']} (+{c['shap_value']:.2f})"
                    for c in contribs_sorted if c["shap_value"] > 0
                ][:4]

                # Negative SHAP = decreases churn risk (protective)
                shap_factors_decrease = [
                    f"{c['feature']} ({c['shap_value']:.2f})"
                    for c in contribs_sorted if c["shap_value"] < 0
                ][:4]

                shap_waterfall_data = {
                    "feature_names": feature_names,
                    "shap_values": [float(v) for v in vals],
                    "base_value": base_val,
                    "top_drivers": [c["feature"] for c in contribs_sorted[:5]]
                }
        except Exception as e:
            # Fallback if SHAP computation encounters an issue
            shap_waterfall_data = None

    # Generate Retention Recommendations
    top_driver_names = shap_waterfall_data["top_drivers"] if shap_waterfall_data else None
    strategy = generate_retention_strategy(customer_dict, proba, top_driver_names)

    return {
        "churn_probability": round(proba, 4),
        "churn_percentage": round(proba * 100, 1),
        "risk_level": risk_level,
        "model_used": model_name,
        "segment": segment_info,
        "retention_strategy": strategy,
        "shap_drivers": {
            "increasing_risk": shap_factors_increase,
            "decreasing_risk": shap_factors_decrease,
            "waterfall_data": shap_waterfall_data
        }
    }


def predict_batch(
    df: pd.DataFrame,
    model_name: str = "Random Forest"
) -> pd.DataFrame:
    """
    Run batch scoring across an entire DataFrame.
    """
    pipeline = load_model_pipeline(model_name)
    df_formatted = format_customer_input(df)

    probas = pipeline.predict_proba(df_formatted)[:, 1]

    result = df.copy()
    result["churn_probability"] = probas
    result["Risk_Level"] = result["churn_probability"].apply(get_risk_category)

    # Assign segmentation
    from src.segmentation import segment_dataframe
    result = segment_dataframe(result, prob_col="churn_probability")

    return result
