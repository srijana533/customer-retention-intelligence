"""
Data processing module for Customer Retention Intelligence.
Handles dataset ingestion, cleaning, transformation pipelines,
and train/test partitioning.
"""

from typing import Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    ID_COLUMN
)


def load_raw_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load raw Telco Customer Churn dataset.
    """
    path = filepath if filepath is not None else RAW_DATA_PATH
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame, drop_id: bool = True) -> pd.DataFrame:
    """
    Clean raw Telco dataset:
    - Coerce TotalCharges to numeric, replacing whitespace with NaN.
    - Impute TotalCharges for 0-tenure accounts as 0.0 (new signups).
    - Map target 'Churn' from ('Yes', 'No') to (1, 0) if present.
    - Optionally drop customerID.
    """
    cleaned = df.copy()

    # TotalCharges conversion
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
        # Customers with tenure == 0 haven't had a billing cycle yet; total charges = 0.0
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0.0)

    # Standardize SeniorCitizen as int/category
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)

    # Encode target if present
    if TARGET_COLUMN in cleaned.columns and cleaned[TARGET_COLUMN].dtype == object:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    # Drop ID column if requested
    if drop_id and ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """
    Construct a Scikit-Learn ColumnTransformer pipeline:
    - Numerical: Median imputation + StandardScaler
    - Categorical: Most-frequent imputation + OneHotEncoder
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into stratified train and test partitions.
    """
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test
