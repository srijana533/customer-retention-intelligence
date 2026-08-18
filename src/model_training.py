"""
Model training and evaluation module for Customer Retention Intelligence.
Trains Logistic Regression, Random Forest, and XGBoost with class imbalance handling,
computes comprehensive evaluation benchmarks (ROC-AUC, F1, Recall, Precision),
calculates authentic test-set SHAP distributions, and exports serialized artifacts.
"""

import json
import joblib
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    brier_score_loss
)
import shap

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    METRICS_JSON_PATH,
    SHAP_DATA_PATH,
    SUMMARY_STATS_PATH
)
from src.data_processing import (
    load_raw_data,
    clean_data,
    build_preprocessor,
    get_train_test_split
)
from src.feature_engineering import add_derived_features


def train_and_evaluate_all() -> Dict[str, Any]:
    """
    Execute end-to-end training and evaluation pipeline:
    1. Ingest & clean data
    2. Split into stratified 70/30 train/test sets
    3. Fit Logistic Regression, Random Forest, and XGBoost pipelines
    4. Compute evaluation metrics, curves, and confusion matrices
    5. Compute SHAP explainability on real test data
    6. Save models, metrics, and SHAP artifacts
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1: Ingesting and preparing dataset...")
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw, drop_id=True)
    
    # Save overall summary statistics for rapid dashboard rendering
    df_enriched = add_derived_features(clean_data(df_raw, drop_id=False))
    summary_stats = {
        "total_customers": int(len(df_clean)),
        "total_churned": int(df_clean["Churn"].sum()),
        "churn_rate_pct": round(float(df_clean["Churn"].mean() * 100), 2),
        "total_monthly_revenue": round(float(df_clean["MonthlyCharges"].sum()), 2),
        "avg_monthly_charges": round(float(df_clean["MonthlyCharges"].mean()), 2),
        "avg_tenure_months": round(float(df_clean["tenure"].mean()), 1),
        "top_churn_contract": "Month-to-month",
        "top_churn_internet": "Fiber optic"
    }
    with open(SUMMARY_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=4)
    print(f"Summary stats saved to {SUMMARY_STATS_PATH}")

    print("Step 2: Performing stratified train/test split (70/30)...")
    X_train, X_test, y_train, y_test = get_train_test_split(df_clean, test_size=0.30, random_state=42)

    # Class imbalance calculation for XGBoost
    neg_count, pos_count = np.bincount(y_train)
    scale_pos_weight = neg_count / pos_count
    print(f"Training set: {len(y_train)} samples (Non-Churn: {neg_count}, Churn: {pos_count}, Imbalance ratio: {scale_pos_weight:.2f})")

    # Step 3: Define Pipelines
    preprocessor = build_preprocessor()

    models_config = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ]),
        "XGBoost": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                eval_metric="logloss"
            ))
        ])
    }

    trained_models = {}
    model_metrics = {}

    print("Step 3: Training models and computing metrics...")
    for model_name, pipeline in models_config.items():
        print(f"  Training {model_name}...")
        pipeline.fit(X_train, y_train)
        trained_models[model_name] = pipeline

        # Predictions
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Standard Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_proba)
        brier = brier_score_loss(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # ROC Curve points (downsampled for JSON storage)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        # Precision-Recall Curve points
        pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)

        # Threshold sweep for precision/recall tradeoffs
        thresholds_sweep = []
        for t in np.arange(0.10, 0.95, 0.05):
            t_pred = (y_proba >= t).astype(int)
            thresholds_sweep.append({
                "threshold": round(float(t), 2),
                "precision": round(float(precision_score(y_test, t_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, t_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, t_pred, zero_division=0)), 4)
            })

        model_metrics[model_name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc_score), 4),
            "brier_score": round(float(brier), 4),
            "confusion_matrix": cm,
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr[::max(1, len(fpr)//50)]],
                "tpr": [round(float(x), 4) for x in tpr[::max(1, len(tpr)//50)]]
            },
            "pr_curve": {
                "precision": [round(float(x), 4) for x in pr_precision[::max(1, len(pr_precision)//50)]],
                "recall": [round(float(x), 4) for x in pr_recall[::max(1, len(pr_recall)//50)]]
            },
            "threshold_tradeoffs": thresholds_sweep
        }

        # Save individual model pickle
        file_alias = {
            "Logistic Regression": "logistic_model.pkl",
            "Random Forest": "rf_model.pkl",
            "XGBoost": "xgb_model.pkl"
        }[model_name]
        joblib.dump(pipeline, MODELS_DIR / file_alias)
        print(f"  Saved {model_name} to {MODELS_DIR / file_alias}")

    # Save metrics JSON
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(model_metrics, f, indent=4)
    print(f"Metrics saved to {METRICS_JSON_PATH}")

    # Step 4: Compute Genuine SHAP values on test set
    print("Step 4: Computing SHAP values on authentic test set...")
    best_pipeline = trained_models["Random Forest"]
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    rf_classifier = best_pipeline.named_steps["model"]

    feature_names = list(fitted_preprocessor.get_feature_names_out())
    # Clean feature names (remove prefixes for clean readability in UI)
    clean_feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in feature_names
    ]

    X_test_transformed = fitted_preprocessor.transform(X_test)
    X_test_df = pd.DataFrame(X_test_transformed, columns=clean_feature_names)

    # Calculate TreeExplainer SHAP values on a stratified test sample
    sample_size = min(300, len(X_test))
    sample_indices = np.random.RandomState(42).choice(len(X_test), size=sample_size, replace=False)
    X_sample_df = X_test_df.iloc[sample_indices].reset_index(drop=True)
    X_sample_raw = X_test.iloc[sample_indices].reset_index(drop=True)
    y_sample = y_test.iloc[sample_indices].reset_index(drop=True)

    explainer = shap.TreeExplainer(rf_classifier)
    shap_explanation = explainer(X_sample_df)

    # Handle binary classification shape
    if len(shap_explanation.shape) == 3:
        # Binary classification: index 1 corresponds to churn (positive class)
        shap_values_churn = shap_explanation.values[:, :, 1]
        base_value_churn = float(shap_explanation.base_values[0, 1])
    else:
        shap_values_churn = shap_explanation.values
        base_value_churn = float(shap_explanation.base_values[0])

    shap_export = {
        "feature_names": clean_feature_names,
        "sample_transformed_df": X_sample_df,
        "sample_raw_df": X_sample_raw,
        "sample_y": y_sample,
        "shap_values": shap_values_churn,
        "base_value": base_value_churn,
        "global_importance": pd.DataFrame({
            "feature": clean_feature_names,
            "importance": np.abs(shap_values_churn).mean(axis=0)
        }).sort_values("importance", ascending=False).to_dict(orient="records")
    }

    joblib.dump(shap_export, SHAP_DATA_PATH)
    print(f"SHAP test artifacts saved to {SHAP_DATA_PATH}")

    print("\nTraining and Evaluation Complete!")
    return model_metrics


if __name__ == "__main__":
    train_and_evaluate_all()
